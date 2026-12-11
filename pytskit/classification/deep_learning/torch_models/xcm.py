import torch
from torch import nn
import matplotlib.pyplot as plt
from typing import Optional
NoneType = type(None)
#adapted from: https://github.com/timeseriesAI/tsai/blob/main/tsai/models/XCM.py
from .layers import(
    Squeeze,
    Unsqueeze, 
    Conv2d, 
    Conv1d, 
    Concat, 
    Reshape, 
    GAP1d, 
    GACP1d, 
    SigmoidRange, 
    LinBnDrop,
    get_acts_and_grads,
    ifnone,
    BatchNorm,
    is_listy
)

class XCM(nn.Module):
    """
    XCM classifier.

    This class defines the XCM (eXplainable Convolutional Model) which uses a combination of Conv2d and Conv1d layers
    to process input time series data. It also includes a method for visualizing the Grad-CAM (Gradient-weighted 
    Class Activation Mapping) to provide interpretability of the model's predictions.

    Parameters
    ----------
    c_in : int
        Number of input channels.
        
    c_out : int
        Number of output channels.
        
    seq_len : Optional[int]
        Length of the input sequences.
        
    nf : int
        Number of filters for the convolutional layers.
        
    window_perc : float
        Percentage of the sequence length to define the window size for convolution.
        
    flatten : bool
        Whether to flatten the output before the final layer.
        
    custom_head : callable
        Custom head to replace the default one.
        
    concat_pool : bool
        Whether to use concatenated pooling.
        
    fc_dropout : float
        Dropout rate for the fully connected layers.
        
    bn : bool
        Whether to use batch normalization.
        
    y_range : tuple
        Range for the output values.
        
    kwargs : Additional arguments for the custom head.
    """
    
    def __init__(self, 
                 c_in:int, 
                 c_out:int, 
                 seq_len:Optional[int]=None, 
                 nf:int=128, 
                 window_perc:float=1., 
                 flatten:bool=False, 
                 custom_head:callable=None, 
                 concat_pool:bool=False, 
                 fc_dropout:float=0., 
                 bn:bool=False, 
                 y_range:tuple=None, 
                 **kwargs
                 ):
        
        super().__init__()
        
        #calculate the window size
        window_size = int(round(seq_len * window_perc, 0))

        
        self.conv2dblock = nn.Sequential(*[Unsqueeze(1), 
                                        Conv2d(1, nf, kernel_size=(1, window_size), padding='same'), 
                                        BatchNorm(nf), 
                                        nn.ReLU()]
                                        )
        
        self.conv2d1x1block = nn.Sequential(*[nn.Conv2d(nf, 1, kernel_size=1), 
                                              nn.ReLU(), 
                                              Squeeze(1)]
                                            )
        
        self.conv1dblock = nn.Sequential(*[Conv1d(c_in, nf, kernel_size=window_size, padding='same'), 
                                           BatchNorm(nf, ndim=1), 
                                           nn.ReLU()]
                                        )
        
        self.conv1d1x1block = nn.Sequential(*[nn.Conv1d(nf, 1, kernel_size=1), 
                                              nn.ReLU()]
                                            )
        
        self.concat = Concat()
        
        self.conv1d = nn.Sequential(*[Conv1d(c_in + 1, nf, kernel_size=window_size, padding='same'), 
                                      BatchNorm(nf, ndim=1), 
                                      nn.ReLU()])
            
        self.head_nf = nf
        self.c_out = c_out
        self.seq_len = seq_len

        if custom_head: 
            self.head = custom_head(self.head_nf, c_out, seq_len, **kwargs)
        else: 
            self.head = self.create_head(self.head_nf, c_out, seq_len, flatten=flatten, concat_pool=concat_pool, 
                                           fc_dropout=fc_dropout, bn=bn, y_range=y_range)

    def forward(self, x):
        """
        Forward pass of the XCM model.
        
        Parameters
        ----------
        x : Tensor
            Input tensor of shape (batch_size, c_in, seq_len)
        
        Returns
        -------
        out : Tensor
            Output tensor of the model.
        """
        
        x1 = self.conv2dblock(x)
        x1 = self.conv2d1x1block(x1)

        x2 = self.conv1dblock(x)
        x2 = self.conv1d1x1block(x2)
        
        out = self.concat((x2, x1))
        out = self.conv1d(out)
        out = self.head(out)
        return out
    
    def create_head(self, 
                    nf, 
                    c_out, 
                    seq_len=None, 
                    flatten=False, 
                    concat_pool=False, 
                    fc_dropout=0., 
                    bn=False, 
                    y_range=None
                    ):
        """
        Create the head of the model.

        Parameters
        ----------
        nf : int
            Number of filters for the convolutional layers.
            
        c_out : int
            Number of output channels.
            
        seq_len : Optional[int]
            Length of the input sequences.
            
        flatten : bool
            Whether to flatten the output before the final layer.
            
        concat_pool : bool
            Whether to use concatenated pooling.
            
        fc_dropout : float
            Dropout rate for the fully connected layers.
            
        bn : bool
            Whether to use batch normalization.
            
        y_range : tuple
            Range for the output values.

        Returns
        -------
        nn.Sequential
            Head of the model.
        """
        if flatten: 
            nf *= seq_len
            
            layers = [Reshape()]
        else: 
            if concat_pool: nf *= 2
            
            layers = [GACP1d(1) if concat_pool else GAP1d(1)]

        layers += [LinBnDrop(nf, c_out, bn=bn, p=fc_dropout)]

        if y_range: layers += [SigmoidRange(*y_range)]
        
        return nn.Sequential(*layers)
    

    def show_gradcam(self, 
                     x, 
                     y=None, 
                     detach=True, 
                     cpu=True, 
                     apply_relu=True, 
                     cmap='inferno', 
                     figsize=None, 
                     **kwargs
                    ):
        """
        Display the Grad-CAM (Gradient-weighted Class Activation Mapping) for interpretability.
        
        Parameters
        ----------
        x : Tensor
            Input tensor of shape (batch_size, c_in, seq_len).
            
        y : Optional[Tensor]
            Target tensor of shape (batch_size, c_out).
            
        detach : bool
            Whether to detach the tensors.
            
        cpu : bool
            Whether to move the tensors to CPU.
            
        apply_relu : bool
            Whether to apply ReLU activation to the attribution maps.
            
        cmap : str
            Colormap for the Grad-CAM visualization.
            
        figsize : Optional[tuple]
            Size of the figure for the plot.
            
        kwargs : Additional arguments for the plot.
        
        Returns
        -------
        None
            Displays the Grad-CAM visualization.
        """

        att_maps = get_attribution_map(self, 
                                       [self.conv2dblock, self.conv1dblock], 
                                       x, 
                                       y=y, 
                                       detach=detach, 
                                       cpu=cpu, 
                                       apply_relu=apply_relu)
        
        #normalization
        att_maps[0] = (att_maps[0] - att_maps[0].min()) / (att_maps[0].max() - att_maps[0].min())
        att_maps[1] = (att_maps[1] - att_maps[1].min()) / (att_maps[1].max() - att_maps[1].min())

        #figure size
        figsize = ifnone(figsize, (10, 10))

        #first figure with observed variables
        fig = plt.figure(figsize=figsize, **kwargs)
        ax = plt.axes()
        plt.title('Observed variables')
        if att_maps[0].ndim == 3:
            att_maps[0] = att_maps[0].mean(0)
        im = ax.imshow(att_maps[0], cmap=cmap)
        cax = fig.add_axes([ax.get_position().x1+0.01,ax.get_position().y0,0.02,ax.get_position().height])
        plt.colorbar(im, cax=cax)
        plt.show()

        #second figure with observed variables
        fig = plt.figure(figsize=figsize, **kwargs)
        ax = plt.axes()
        plt.title('Time')
        if att_maps[1].ndim == 3:
            att_maps[1] = att_maps[1].mean(0)
        im = ax.imshow(att_maps[1], cmap=cmap)
        cax = fig.add_axes([ax.get_position().x1+0.01,ax.get_position().y0,0.02,ax.get_position().height])
        plt.colorbar(im, cax=cax)
        plt.show()

def get_attribution_map(model, 
                        modules, 
                        x, 
                        y=None, 
                        detach=True, 
                        cpu=False, 
                        apply_relu=True):
        """
        Computes the Grad-CAM (Gradient-weighted Class Activation Mapping) attribution maps.
        
        Parameters
        ----------
        model : nn.Module
            The neural network model.
        modules : list of nn.Module
            List of modules (layers) to compute Grad-CAM for.
        x : Tensor
            Input tensor.
        y : Optional[Tensor]
            Target tensor for which to compute the Grad-CAM.
        detach : bool
            Whether to detach the tensors from the computational graph.
        cpu : bool
            Whether to move the tensors to CPU.
        apply_relu : bool
            Whether to apply ReLU activation to the attribution maps.
        
        Returns
        -------
        List[Tensor] or Tensor
            The computed Grad-CAM attribution maps.
        """

        def _get_attribution_map(A_k, w_ck):
            """
            Inner function to compute the attribution map for given activations and gradients.
            
            Parameters
            ----------
            A_k : Tensor
                Activation maps.
            w_ck : Tensor
                Gradients.
            
            Returns
            -------
            Tensor
                Computed Grad-CAM attribution map.
            """
            # Determine the dimension to average the gradients over
            dim = (0, 2, 3) if A_k.ndim == 4 else (0, 2)
            w_ck = w_ck.mean(dim, keepdim=True)
            
            # Compute the weighted sum of activation maps
            L_c = (w_ck * A_k).sum(1)
            
            # Apply ReLU activation if specified
            if apply_relu: 
                L_c = nn.ReLU()(L_c)
            
            # Adjust dimensions of the attribution map
            if L_c.ndim == 3:  
                return L_c.squeeze(0) if L_c.shape[0] == 1 else L_c
            else: 
                return L_c.repeat(x.shape[1], 1) if L_c.shape[0] == 1 else L_c.unsqueeze(1).repeat(1, x.shape[1], 1)

        # Ensure the input tensor x has the correct number of dimensions
        if x.ndim == 1: 
            x = x[None, None]
        elif x.ndim == 2: 
            x = x[None]
        
        # Get activation maps and gradients
        A_k, w_ck = get_acts_and_grads(model, modules, x, y, detach=detach, cpu=cpu)
        
        # If multiple activation maps are returned, compute attribution maps for each
        if is_listy(A_k): 
            return [_get_attribution_map(A_k[i], w_ck[i]) for i in range(len(A_k))]
        else: 
            return _get_attribution_map(A_k, w_ck)
