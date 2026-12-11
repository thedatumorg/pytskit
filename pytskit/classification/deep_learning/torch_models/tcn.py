import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

class Chomp1d(nn.Module):
    """
    Chomps the input tensor to remove padding on the time dimension.

    Args:
        chomp_size (int): Number of time steps to remove from the end of the tensor.

    Methods:
        forward(x): Forward pass of the Chomp1d layer.
    """
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        """
        Forward pass of the Chomp1d layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Chomped tensor with reduced time dimension.
        """
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    """
    Temporal block for the Temporal Convolutional Network (TCN).

    Args:
        n_inputs (int): Number of input channels.
        n_outputs (int): Number of output channels.
        kernel_size (int): Size of the convolutional kernel.
        stride (int): Stride for the convolutional layers.
        dilation (int): Dilation factor for the convolutional layers.
        padding (int): Padding for the convolutional layers.
        dropout (float, optional): Dropout rate. Default is 0.2.

    Methods:
        init_weights(): Initialize the weights of the convolutional layers.
        forward(x): Forward pass of the temporal block.
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        """
        Initialize the weights of the convolutional layers.

        The weights are initialized with a normal distribution.
        """
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        """
        Forward pass of the temporal block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the temporal block.
        """
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TemporalConvNet(nn.Module):
    """
    Temporal Convolutional Network (TCN) for sequence modeling.

    Args:
        num_inputs (int): Number of input channels.
        num_channels (list): List of number of channels for each temporal block.
        kernel_size (int, optional): Size of the convolutional kernel. Default is 2.
        dropout (float, optional): Dropout rate. Default is 0.2.

    Methods:
        forward(x): Forward pass of the TCN.
    """
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2, n_classes = 3):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass of the TCN.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the TCN.
        """
        return self.network(x)
    
class TCNClassifierModel(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size, dropout, num_classes):
        super().__init__()

        self.tcn = TemporalConvNet(num_inputs, num_channels, kernel_size, dropout)
        self.gap = nn.AdaptiveAvgPool1d(1)  # Global average pooling
        self.classifier = nn.Linear(num_channels[-1], num_classes)

    def forward(self, x):
        x = self.tcn(x)              # [B, C, T]
        print("input shape", x.shape)  # should be [B, 1, 251]
        x = self.gap(x).squeeze(-1)  # [B, C]
        return self.classifier(x)    # [B, num_classes]