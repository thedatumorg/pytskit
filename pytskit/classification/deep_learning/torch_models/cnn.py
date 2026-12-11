import torch
from torch import nn

class CNN(nn.Module):
    """
    Convolutional Neural Network (CNN) for time series data.

    Args:
        in_channels (int, optional): Number of input channels.
        out_channels (int, optional): Number of output channels.
        kernel_size (int): Size of the convolutional kernel. Default is 7.
        avg_pool_size (int): Size of the average pooling kernel. Default is 3.
        n_conv_layers (int): Number of convolutional layers. Default is 2.
        filter_sizes (list, optional): List of filter sizes for each convolutional layer.
        activation (str): Activation function. Default is 'relu'.
        padding (str): Padding type. Default is 'same'.
        random_state (int): Random seed for reproducibility. Default is 0.

    Methods:
        forward(X): Forward pass of the CNN.
    """
    def __init__(
        self,
        in_channels=None,
        out_channels=None,
        kernel_size=7,
        avg_pool_size=3,
        n_conv_layers=2,
        filter_sizes=None,
        activation='relu',
        padding='same',
        random_state=0
    ):
        super(CNN, self).__init__()

        self.random_state = random_state
        self.padding = padding
        self.kernel_size = kernel_size
        self.avg_pool_size = avg_pool_size
        self.n_conv_layers = n_conv_layers
        self.filter_sizes = filter_sizes if filter_sizes is not None else [6, 12]

        self.act = nn.ReLU() if activation == 'relu' else nn.Identity()

        self.conv1 = nn.Conv1d(
            in_channels=in_channels,
            out_channels=self.filter_sizes[0],
            kernel_size=self.kernel_size,
            padding=padding
        )

        self.pool1 = nn.AvgPool1d(kernel_size=self.avg_pool_size)

        self.cnn = nn.ModuleList([self.conv1, self.act, self.pool1])

        for i in range(1, self.n_conv_layers):
            conv_n = nn.Conv1d(
                self.filter_sizes[i - 1],
                self.filter_sizes[i],
                kernel_size=self.kernel_size,
                padding=padding
            )
            pool_n = nn.AvgPool1d(kernel_size=self.avg_pool_size)
            self.cnn.extend([conv_n, self.act, pool_n])
        
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(self.filter_sizes[-1], out_channels)
    
    def forward(self, X):
        """
        Forward pass of the CNN.

        Args:
            X (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the CNN.
        """
        out = X
        for layer in self.cnn:
            out = layer(out)
        
        out = self.gap(out)
        out = torch.squeeze(out, dim=-1)
        out = self.fc(out)

        return out

class InverseCNN(nn.Module):
    """
    Inverse Convolutional Neural Network (InverseCNN) for time series data.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        out_len (int): Length of the output sequence.
        kernel_size (int): Size of the convolutional kernel. Default is 7.
        kernel_sizes (list, optional): List of kernel sizes for each convolutional layer.
        avg_pool_size (int): Size of the average pooling kernel. Default is 3.
        n_conv_layers (int): Number of convolutional layers. Default is 2.
        n_linear_layers (int): Number of linear layers. Default is 1.
        linear_layer_sizes (list, optional): List of sizes for each linear layer.
        filter_sizes (list, optional): List of filter sizes for each convolutional layer.
        activation (str): Activation function. Default is 'relu'.
        padding (str): Padding type. Default is 'same'.
        random_state (int): Random seed for reproducibility. Default is 0.

    Methods:
        forward(X): Forward pass of the InverseCNN.
    """
    def __init__(self,
                in_channels,
                out_channels,
                out_len,
                kernel_size=7,
                kernel_sizes=None,
                avg_pool_size=3,
                n_conv_layers=2,
                n_linear_layers=1,
                linear_layer_sizes=None,
                filter_sizes=None,
                activation='relu',
                padding='same',
                random_state=0     
            ):
        super(InverseCNN, self).__init__()

        self.random_state = random_state
        self.padding = padding
        self.kernel_size = kernel_size
        self.avg_pool_size = avg_pool_size
        self.n_conv_layers = n_conv_layers
        self.filter_sizes = filter_sizes if filter_sizes is not None else [6, 12]
        self.kernel_sizes = kernel_sizes if kernel_sizes is not None else [7, 9]
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.out_len = out_len
        self.n_linear_layers = n_linear_layers

        self.act = nn.ReLU() if activation == 'relu' else nn.Identity()

        self.cnn = nn.ModuleList()
        if n_linear_layers == 1:
            self.fc = nn.Linear(in_channels, out_len)

        self.conv1 = nn.Conv1d(1, out_channels=self.filter_sizes[0], kernel_size=self.kernel_size, padding=self.padding)
        self.cnn.append(self.conv1)
        self.cnn.append(self.act)

        for i in range(1, self.n_conv_layers):
            conv_n = nn.Conv1d(
                self.filter_sizes[i - 1],
                self.filter_sizes[i],
                kernel_size=self.kernel_size,
                padding=self.padding
            )
            self.cnn.append(conv_n)
            self.cnn.append(self.act)

        self.conv_out = nn.Conv1d(in_channels=self.filter_sizes[-1], out_channels=self.out_channels, kernel_size=self.kernel_size, padding=self.padding)

    def forward(self, X):
        """
        Forward pass of the InverseCNN.

        Args:
            X (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the InverseCNN.
        """
        out = X
        out = self.fc(out)
        out = torch.unsqueeze(out, dim=1)
        out = self.act(self.conv1(out))

        for block in self.cnn:
            out = block(out)

        out = self.conv_out(out)

        return out