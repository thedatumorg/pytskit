__all__ = ['gMLP']

import torch.nn as nn
import torch.nn.functional as F

#Adapted from: https://github.com/timeseriesAI/tsai/blob/main/tsai/models/gMLP.py

class _SpatialGatingUnit(nn.Module):
    """
    Spatial Gating Unit (SGU) for the gMLP architecture.

    Args:
        d_ffn (int): Dimension of the feedforward network.
        seq_len (int): Length of the input sequence.

    Attributes:
        norm (nn.LayerNorm): Layer normalization for the input.
        spatial_proj (nn.Conv1d): Convolutional layer for spatial projection.

    Methods:
        forward(x): Forward pass for the SGU.
    """

    def __init__(self, d_ffn, seq_len):
        super().__init__()
        self.norm = nn.LayerNorm(d_ffn)
        self.spatial_proj = nn.Conv1d(seq_len, seq_len, kernel_size=1)
        nn.init.constant_(self.spatial_proj.bias, 1.0)
        nn.init.normal_(self.spatial_proj.weight, std=1e-6)

    def forward(self, x):
        """
        Forward pass for the Spatial Gating Unit.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, d_ffn).

        Returns:
            torch.Tensor: Output tensor after applying spatial gating.
        """
        u, v = x.chunk(2, dim=-1)
        v = self.norm(v)
        v = self.spatial_proj(v)
        out = u * v
        return out


class _gMLPBlock(nn.Module):
    """
    gMLP Block consisting of normalization, channel projections, and a spatial gating unit.

    Args:
        d_model (int): Dimension of the input features.
        d_ffn (int): Dimension of the feedforward network.
        seq_len (int): Length of the input sequence.

    Attributes:
        norm (nn.LayerNorm): Layer normalization for the input.
        channel_proj1 (nn.Linear): First linear projection layer.
        channel_proj2 (nn.Linear): Second linear projection layer.
        sgu (_SpatialGatingUnit): Spatial Gating Unit for the block.

    Methods:
        forward(x): Forward pass for the gMLP block.
    """

    def __init__(self, d_model, d_ffn, seq_len):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.channel_proj1 = nn.Linear(d_model, d_ffn * 2)
        self.channel_proj2 = nn.Linear(d_ffn, d_model)
        self.sgu = _SpatialGatingUnit(d_ffn, seq_len)

    def forward(self, x):
        """
        Forward pass for the gMLP Block.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, d_model).

        Returns:
            torch.Tensor: Output tensor after applying the gMLP block operations.
        """
        residual = x
        x = self.norm(x)
        x = F.gelu(self.channel_proj1(x))
        x = self.sgu(x)
        x = self.channel_proj2(x)
        out = x + residual
        return out


class _gMLPBackbone(nn.Module):
    """
    gMLP Backbone consisting of multiple gMLP blocks.

    Args:
        d_model (int): Dimension of the input features. Default is 256.
        d_ffn (int): Dimension of the feedforward network. Default is 512.
        seq_len (int): Length of the input sequence. Default is 256.
        depth (int): Number of gMLP blocks. Default is 6.

    Attributes:
        model (nn.Sequential): Sequential container of gMLP blocks.

    Methods:
        forward(x): Forward pass for the gMLP backbone.
    """

    def __init__(self, d_model=256, d_ffn=512, seq_len=256, depth=6):
        super().__init__()
        self.model = nn.Sequential(
            *[_gMLPBlock(d_model, d_ffn, seq_len) for _ in range(depth)]
        )

    def forward(self, x):
        """
        Forward pass for the gMLP Backbone.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, d_model).

        Returns:
            torch.Tensor: Output tensor after applying the gMLP backbone.
        """
        return self.model(x)


class gMLP(_gMLPBackbone):
    """
    Generalized MLP (gMLP) model for sequence processing.

    Args:
        c_in (int): Number of input channels.
        c_out (int): Number of output channels.
        seq_len (int): Length of the input sequence.
        patch_size (int): Size of the patches. Default is 1.
        d_model (int): Dimension of the input features. Default is 256.
        d_ffn (int): Dimension of the feedforward network. Default is 512.
        depth (int): Number of gMLP blocks. Default is 6.

    Attributes:
        patcher (nn.Conv1d): Convolutional layer for patching input sequence.
        head (nn.Linear): Linear layer for producing the final output.

    Methods:
        forward(x): Forward pass for the gMLP model.
    """

    def __init__(
        self,
        c_in,
        c_out,
        seq_len,
        patch_size=1,
        d_model=256,
        d_ffn=512,
        depth=6,
    ):
        assert seq_len % patch_size == 0, "`seq_len` must be divisible by `patch_size`"
        super().__init__(d_model, d_ffn, seq_len // patch_size, depth)
        self.patcher = nn.Conv1d(
            c_in, d_model, kernel_size=patch_size, stride=patch_size
        )
        self.head = nn.Linear(d_model, c_out)

    def forward(self, x):
        """
        Forward pass for the gMLP model.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, c_in, seq_len).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, c_out).
        """
        patches = self.patcher(x)
        batch_size, num_channels, _ = patches.shape
        patches = patches.permute(0, 2, 1)
        patches = patches.view(batch_size, -1, num_channels)
        embedding = self.model(patches)
        embedding = embedding.mean(dim=1)
        out = self.head(embedding)
        return out
