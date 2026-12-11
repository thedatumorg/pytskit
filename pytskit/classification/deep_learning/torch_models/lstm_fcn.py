# LSTM_FCN code was adapted from https://github.com/timeseriesAI/tsai/blob/main/tsai/models/RNN_FCN.py
# Attention code was adapted from https://github.com/timeseriesAI/tsai/blob/main/tsai/models/RNNAttention.py

# %% auto 0
__all__ = ['RNN_FCN', 'LSTM_FCN', 'GRU_FCN', 'MRNN_FCN', 'MLSTM_FCN', 'MGRU_FCN']

import torch.nn as nn
import torch
from .layers import *

# Helper functions
#------------------------------------------------------------------
# `b` if `a` is None else `a`
def ifnone(a, b):
    """
    Return b if a is None, otherwise return a.
    """
    return b if a is None else a

# Transposes tensor (x) into given dimensions
class Transpose(nn.Module):
    """
    Transpose the input tensor along specified dimensions.

    Args:
        dims: Dimensions to transpose.
        contiguous (bool): Whether to make the output contiguous.
    """
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        """
        Forward pass for transposing the input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Transposed tensor.
        """
        if self.contiguous: 
            return torch.transpose(x, *self.dims).contiguous()
        else: 
            return torch.transpose(x, *self.dims)

# Dot-product attention, mask parameter should be None because mask functionality is not implemented
class _ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention mechanism.

    Args:
        d_k (int): Dimension of the keys.

    Methods:
        forward(q, k, v, mask): Compute the attention weights and output.
    """
    def __init__(self, d_k:int): 
        super().__init__()
        self.d_k = d_k

    def forward(self, q:torch.Tensor, k:torch.Tensor, v:torch.Tensor, mask=None):
        """
        Forward pass for the scaled dot-product attention.

        Args:
            q (torch.Tensor): Query tensor.
            k (torch.Tensor): Key tensor.
            v (torch.Tensor): Value tensor.
            mask (torch.Tensor, optional): Mask tensor.

        Returns:
            tuple: Context tensor and attention weights.
        """
        scores = torch.matmul(q, k) / (self.d_k ** 0.5)
        if mask is not None: 
            scores.masked_fill_(mask, -1e9)
        attn = nn.Softmax(dim=-1)(scores)
        context = torch.matmul(attn, v)
        return context, attn

# Multi-headed attention, currently used in LSTM_FCN
class _MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism.

    Args:
        d_model (int): Dimension of the model.
        n_heads (int): Number of attention heads.
        d_k (int): Dimension of the keys.
        d_v (int): Dimension of the values.

    Methods:
        forward(Q, K, V, mask): Compute the multi-head attention output.
    """
    def __init__(self, d_model:int, n_heads:int, d_k:int, d_v:int):
        super().__init__()
        self.n_heads, self.d_k, self.d_v = n_heads, d_k, d_v
        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=False)
        self.W_O = nn.Linear(n_heads * d_v, d_model, bias=False)

    def forward(self, Q:torch.Tensor, K:torch.Tensor, V:torch.Tensor, mask=None):
        """
        Forward pass for the multi-head attention.

        Args:
            Q (torch.Tensor): Query tensor.
            K (torch.Tensor): Key tensor.
            V (torch.Tensor): Value tensor.
            mask (torch.Tensor, optional): Mask tensor.

        Returns:
            tuple: Output tensor and attention weights.
        """
        bs = Q.size(0)
        q_s = torch.transpose(torch.as_tensor(self.W_Q(Q)).view(bs, -1, self.n_heads, self.d_k), 1, 2)
        k_s = torch.permute(torch.as_tensor(self.W_K(K)).view(bs, -1, self.n_heads, self.d_k), (0, 2, 3, 1))
        v_s = torch.transpose(torch.as_tensor(self.W_V(V)).view(bs, -1, self.n_heads, self.d_v), 1, 2)
        context, attn = _ScaledDotProductAttention(self.d_k)(q_s, k_s, v_s)
        context = torch.transpose(context, 1, 2).contiguous().view(bs, -1, self.n_heads * self.d_v)
        output = self.W_O(context)
        return output, attn

# Combines 2nd and 3rd dimensions together so that the resulting shape of x is [x.size(0), x.size(1)*x.size(2)]
class Flatten(nn.Module):
    """
    Flatten the input tensor while keeping the batch dimension.

    Methods:
        forward(x): Flatten the input tensor.
    """
    def forward(self, x):
        return torch.as_tensor(x).view(x.size(0), -1)

# Returns a different type of nn based on the input string
def get_activation_fn(activation):
    """
    Return the activation function based on the input string.

    Args:
        activation (str): Name of the activation function.

    Returns:
        nn.Module: Activation function module.
    """
    if activation == "relu": 
        return nn.ReLU()
    elif activation == "gelu": 
        return nn.GELU()
    else: 
        return activation()

# Encoder for multi-headed attention
class _TSTEncoderLayer(nn.Module):
    """
    Transformer Encoder Layer for multi-headed attention.

    Args:
        q_len (int): Length of the input sequence.
        d_model (int): Dimension of the model.
        n_heads (int): Number of attention heads.
        d_k (int, optional): Dimension of the keys.
        d_v (int, optional): Dimension of the values.
        d_ff (int): Dimension of the feedforward network.
        dropout (float): Dropout rate.
        activation (str): Activation function.

    Methods:
        forward(src, mask): Forward pass for the encoder layer.
    """
    def __init__(self, q_len:int, d_model:int, n_heads:int, d_k=None, d_v=None, d_ff:int=256, dropout:float=0.1, activation:str="gelu"):
        super().__init__()
        assert d_model // n_heads, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        d_k = ifnone(d_k, d_model // n_heads)
        d_v = ifnone(d_v, d_model // n_heads)
        self.self_attn = _MultiHeadAttention(d_model, n_heads, d_k, d_v)
        self.dropout_attn = nn.Dropout(dropout)
        self.batchnorm_attn = nn.Sequential(Transpose(1,2), nn.BatchNorm1d(d_model), Transpose(1,2))
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), get_activation_fn(activation), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.dropout_ffn = nn.Dropout(dropout)
        self.batchnorm_ffn = nn.Sequential(Transpose(1,2), nn.BatchNorm1d(d_model), Transpose(1,2))

    def forward(self, src:torch.Tensor, mask=None) -> torch.Tensor:
        """
        Forward pass for the encoder layer.

        Args:
            src (torch.Tensor): Input tensor.
            mask (torch.Tensor, optional): Mask tensor.

        Returns:
            torch.Tensor: Output tensor after applying the encoder layer.
        """
        src2, attn = self.self_attn(src, src, src, mask=mask)
        src = src + self.dropout_attn(src2)
        src = self.batchnorm_attn(src)
        src2 = self.ff(src)
        src = src + self.dropout_ffn(src2)
        src = self.batchnorm_ffn(src)
        return src

# Encoder for multi-headed attention
class _TSTEncoder(nn.Module):
    """
    Transformer Encoder consisting of multiple encoder layers.

    Args:
        q_len (int): Length of the input sequence.
        d_model (int): Dimension of the model.
        n_heads (int): Number of attention heads.
        d_k (int, optional): Dimension of the keys.
        d_v (int, optional): Dimension of the values.
        d_ff (int, optional): Dimension of the feedforward network.
        dropout (float): Dropout rate.
        activation (str): Activation function.
        n_layers (int): Number of encoder layers.

    Methods:
        forward(src): Forward pass for the encoder.
    """
    def __init__(self, q_len, d_model, n_heads, d_k=None, d_v=None, d_ff=None, dropout=0.1, activation='gelu', n_layers=1):
        super().__init__()
        self.layers = nn.ModuleList([_TSTEncoderLayer(q_len, d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, dropout=dropout, activation=activation) for i in range(n_layers)])

    def forward(self, src):
        """
        Forward pass for the encoder.

        Args:
            src (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the encoder layers.
        """
        output = src
        for mod in self.layers: 
            output = mod(output)
        return output

# Squeeze-and-Excitation block used for multi-variate series (not currently implemented)
class SqueezeExciteBlock(nn.Module):
    """
    Squeeze-and-Excitation block for adaptive feature recalibration.

    Args:
        ni (int): Number of input channels.
        reduction (int): Reduction ratio.

    Methods:
        forward(x): Forward pass for the SE block.
    """
    def __init__(self, ni, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Linear(ni, ni // reduction, bias=False), nn.ReLU(), nn.Linear(ni // reduction, ni, bias=False), nn.Sigmoid())

    def forward(self, x):
        """
        Forward pass for the SE block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying SE.
        """
        y = self.avg_pool(x)
        y = self.fc(y).unsqueeze(2)
        return x * y.expand_as(x)

# Swaps the dimensions of tensor x
class Permute(nn.Module):
    """
    Permute the input tensor along specified dimensions.

    Args:
        dims: Dimensions to permute.

    Methods:
        forward(x): Forward pass for permuting the input tensor.
    """
    def __init__(self, *dims): 
        super().__init__()
        self.dims = dims

    def forward(self, x:torch.Tensor) -> torch.Tensor: 
        return x.permute(self.dims)

    def __repr__(self): 
        return f"{self.__class__.__name__}(dims={', '.join([str(d) for d in self.dims])})"

# Concatenates a list of tensors along the given dimension
class Concat1(nn.Module):
    """
    Concatenate tensors along a specified dimension.

    Args:
        dim (int): Dimension to concatenate along.

    Methods:
        forward(*x): Forward pass for concatenation.
    """
    def __init__(self, dim=1): 
        super().__init__()
        self.dim = dim

    def forward(self, *x): 
        return torch.cat(*x, dim=self.dim)

    def __repr__(self): 
        return f'{self.__class__.__name__}(dim={self.dim})'

# Base classifier used to generate the model
class _RNN_FCN_Base(nn.Module):
    """
    Base class for RNN-FCN models.

    Args:
        c_in (int): Number of input channels.
        c_out (int): Number of output channels.
        attention (bool): Whether to use attention mechanism.
        multiheaded (bool): Whether to use multi-headed attention.
        seq_len (int, optional): Length of the input sequence.
        hidden_size (int): Size of the hidden state in the RNN.
        rnn_layers (int): Number of RNN layers.
        bias (bool): Whether to use bias in the RNN.
        cell_dropout (float): Dropout rate for the RNN cells.
        rnn_dropout (float): Dropout rate for the RNN.
        bidirectional (bool): Whether the RNN is bidirectional.
        shuffle1 (bool): Whether to shuffle the input sequence.
        fc_dropout1 (float): Dropout rate for the fully connected layer.
        conv_layers (list): List of convolutional layer sizes.
        kss (list): List of kernel sizes for the convolutional layers.
        se (int): Squeeze-and-Excitation reduction ratio.
        encoder_layers (int): Number of encoder layers.
        n_heads (int): Number of attention heads.
        d_k (int, optional): Dimension of the keys.
        d_v (int, optional): Dimension of the values.
        d_ff (int): Dimension of the feedforward network.
        encoder_dropout (float): Dropout rate for the encoder.
        act (str): Activation function.
        y_range (tuple, optional): Range for the output values.
        verbose (bool): Whether to print verbose messages.
        custom_head (nn.Module, optional): Custom head module.

    Methods:
        forward(x): Forward pass for the RNN-FCN model.
    """
    def __init__(self, c_in, c_out, attention=False, multiheaded=False, seq_len=None, hidden_size=100, rnn_layers=1, bias=True, cell_dropout=0, rnn_dropout=0.8, bidirectional=False, shuffle1=True, 
                 fc_dropout1=0.8, conv_layers=[128, 256, 128], kss=[7, 5, 3], se=0, encoder_layers:int=3, n_heads:int=1, d_k=None, d_v=None, d_ff:int=256, encoder_dropout:float=0.1, 
                 act:str="gelu", y_range=None, verbose:bool=False, custom_head=None):
        super().__init__()
        self.se = se
        self.has_attention = attention
        self.is_multiheaded = multiheaded
        self.is_shuffled = shuffle1 
        self.fc_dropout1 = fc_dropout1

        if shuffle1: 
            assert seq_len is not None, 'need seq_len if shuffle=True'
        
        # RNN
        if attention and multiheaded:
            q_len = seq_len
            self.rnn = nn.LSTM(seq_len if shuffle1 else c_in, hidden_size, num_layers=rnn_layers, bias=bias, batch_first=True, dropout=rnn_dropout, bidirectional=bidirectional)
            d_model = hidden_size * (1 + bidirectional)
            self.encoder = _TSTEncoder(q_len, d_model, n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, dropout=encoder_dropout, activation=act, n_layers=encoder_layers)
            self.head_nf = q_len * d_model
            if custom_head is not None: 
                if isinstance(custom_head, nn.Module): 
                    self.head = custom_head
                else: 
                    self.head = custom_head(d_model, c_out, seq_len)
            else:
                self.head = self.create_head(self.head_nf, c_out, act=act, fc_dropout=fc_dropout1, y_range=y_range)
        elif attention:
            self.attention = _ScaledDotProductAttention(d_k=(hidden_size * (1 + bidirectional)))
            self.head_nf = hidden_size * (2 if bidirectional else 1) * seq_len
            self.rnn = nn.LSTM(seq_len if shuffle1 else c_in, hidden_size, num_layers=rnn_layers, bias=bias, batch_first=True, dropout=cell_dropout, bidirectional=bidirectional)
        else:
            self.rnn = nn.LSTM(seq_len if shuffle1 else c_in, hidden_size, num_layers=rnn_layers, bias=bias, batch_first=True, dropout=cell_dropout, bidirectional=bidirectional)
        if rnn_dropout:
            self.rnn_dropout = nn.Dropout(rnn_dropout)
        if not shuffle1:
            self.shuffle = Permute(0, 2, 1)
        
        # FCN
        assert len(conv_layers) == len(kss)
        self.convblock1 = nn.Conv1d(c_in, conv_layers[0], kss[0])
        if se != 0:
            self.se1 = SqueezeExciteBlock(conv_layers[0], se)
        self.convblock2 = nn.Conv1d(conv_layers[0], conv_layers[1], kss[1])
        if se != 0:
            self.se2 = SqueezeExciteBlock(conv_layers[1], se)
        self.convblock3 = nn.Conv1d(conv_layers[1], conv_layers[2], kss[2])
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        # Common
        self.concat = Concat1()
        if fc_dropout1:
            self.fc_dropout = nn.Dropout(fc_dropout1)
        self.fc = nn.Linear(hidden_size * (1 + bidirectional) + conv_layers[-1], c_out)
        
    def create_head(self, nf, c_out, act="gelu", fc_dropout=0., y_range=None):
        """
        Create the head for the model.

        Args:
            nf (int): Number of features.
            c_out (int): Number of output channels.
            act (str): Activation function.
            fc_dropout (float): Dropout rate for the fully connected layer.
            y_range (tuple, optional): Range for the output values.

        Returns:
            nn.Sequential: Sequential container with the head layers.
        """
        layers = [get_activation_fn(act), Flatten()]
        if fc_dropout: 
            layers += [nn.Dropout(fc_dropout)]
        if y_range: 
            layers += [nn.Sigmoid(*y_range)]
        return nn.Sequential(*layers)    

    def forward(self, x):  
        """
        Forward pass for the RNN-FCN model.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the RNN-FCN model.
        """
        if not self.is_shuffled:
            rnn_input = self.shuffle(x)
        else:
            rnn_input = x

        output, _ = self.rnn(rnn_input)
        z = output[:, -1]

        if self.has_attention and self.is_multiheaded:
            z = self.encoder(output)
            z = torch.transpose(z, 2, 1).contiguous()
            z = torch.as_tensor(z).view(z.size(0), -1)
        elif self.has_attention:
            rnn_out = z.transpose(1, 0)
            q = k = v = rnn_out
            k = k.transpose(1, 0)
            z, _ = self.attention(q, k, v)
            z = z.transpose(1, 0)
            z = z.reshape(z.shape[0], -1)
        z = self.rnn_dropout(z)
        
        x = self.convblock1(x)
        if self.se:
            x = self.se1(x)
        x = self.convblock2(x)
        if self.se:
            x = self.se2(x)
        x = self.convblock3(x)
        x = self.gap(x)
        x = torch.squeeze(x)
        x = self.concat([z, x])
        if self.fc_dropout1:
            x = self.fc_dropout(x)
        x = self.fc(x)
        return x

# RNN-FCN models with different RNN cells
class RNN_FCN(_RNN_FCN_Base):
    """
    RNN-FCN model with RNN cell.
    """
    _cell = nn.RNN
    
class LSTM_FCN(_RNN_FCN_Base):
    """
    RNN-FCN model with LSTM cell.
    """
    _cell = nn.LSTM
    
class GRU_FCN(_RNN_FCN_Base):
    """
    RNN-FCN model with GRU cell.
    """
    _cell = nn.GRU
    
class MRNN_FCN(_RNN_FCN_Base):
    """
    RNN-FCN model with RNN cell and Squeeze-and-Excitation block.
    """
    _cell = nn.RNN
    def __init__(self, *args, se=16, **kwargs):
        super().__init__(*args, se=se, **kwargs)
    
class MLSTM_FCN(_RNN_FCN_Base):
    """
    RNN-FCN model with LSTM cell and Squeeze-and-Excitation block.
    """
    _cell = nn.LSTM
    def __init__(self, *args, se=16, **kwargs):
        super().__init__(*args, se=se, **kwargs)
    
class MGRU_FCN(_RNN_FCN_Base):
    """
    RNN-FCN model with GRU cell and Squeeze-and-Excitation block.
    """
    _cell = nn.GRU
    def __init__(self, *args, se=16, **kwargs):
        super().__init__(*args, se=se, **kwargs)
