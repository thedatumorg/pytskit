# Adapted from TSAI MLP; https://github.com/timeseriesAI/tsai/blob/main/tsai/models/MLP.py

import torch
import torch.nn as nn
from pytskit.classification.deep_learning.torch_models.layers import LinBnDrop

class MLP(nn.Module):
    """
    Multilayer Perceptron (MLP) for time series data.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        seq_len (int): Length of the input sequence.
        layers (list, optional): List of sizes for each hidden layer. Default is [500, 500, 500].
        ps (list, optional): List of dropout probabilities for each hidden layer. Default is [0.1, 0.1, 0.2].
        act (str, optional): Activation function. Default is 'relu'.
        use_bn (bool, optional): Whether to use batch normalization. Default is False.
        bn_final (bool, optional): Whether to use batch normalization for the final layer. Default is False.
        lin_first (bool, optional): Whether to use linear transformation before activation. Default is False.
        fc_dropout (float, optional): Dropout probability for the final fully connected layer. Default is 0.

    Methods:
        forward(X): Forward pass of the MLP.
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        seq_len,
        layers=[500, 500, 500],
        ps=[0.1, 0.1, 0.2],
        act='relu',
        use_bn=False,
        bn_final=False,
        lin_first=False,
        fc_dropout=0.,
    ):
        super(MLP, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.act = nn.ReLU(inplace=True) if act == 'relu' else act
        self.use_bn = use_bn
        self.bn_final = bn_final
        self.lin_first = lin_first
        
        self.mlp = nn.ModuleList()
        shapes = [in_channels * seq_len] + layers
        for i in range(len(shapes) - 1):
            self.mlp.append(LinBnDrop(shapes[i], shapes[i+1], use_bn, ps[i], self.act, lin_first=self.lin_first))
        _head = [LinBnDrop(shapes[-1], out_channels, bn=bn_final, p=fc_dropout)]
        self.head = nn.Sequential(*_head)

    def forward(self, X):
        """
        Forward pass of the MLP.

        Args:
            X (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the MLP.
        """
        X = torch.flatten(X, start_dim=1)
        for mlp in self.mlp:
            X = mlp(X)
        return self.head(X)