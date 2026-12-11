import torch
import torch.nn as nn
import torch.optim as optim
import time
import numpy as np

from types import SimpleNamespace
from torch.utils.data import DataLoader, TensorDataset

from ...data.data_utils import split_time
from ...data.dataset import DeepLearningTimeSeriesDataset
from .deeplearning_base import DeepLearningForecaster

from ..base import register

@register("tide")
class TiDEForecaster(DeepLearningForecaster):
    """
    TiDE — Time-series Dense Encoder for long-term forecasting.

    Overview:
        TiDE (Time-series Dense Encoder) is a lightweight and efficient forecasting 
        architecture designed for long-term horizons. It replaces attention mechanisms 
        with a multilayer perceptron (MLP)-based encoder–decoder structure, enabling 
        strong performance with significantly reduced computational cost.

        The model decomposes the input sequence into trend and seasonal components,
        applies down-sampling for long-context aggregation, and uses dense MLP blocks 
        to capture complex temporal dependencies. TiDE is optimized for robustness, 
        scalability, and efficiency across multivariate long-term forecasting tasks.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Length of the input look-back window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Conditioning length for decoder (unused in TiDE).
    patch_len : int, default=16
        Length of local patches used for encoder input segmentation.
    device : str, optional
        Device specifier (e.g., "cuda" or "cpu"). If None, defaults to "cuda" when
        available; otherwise "cpu".

    model_config : dict, optional
        Dictionary of model hyperparameters. Supported keys include:
        - model : str  
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - d_ff : int  
        - e_layers : int  
        - d_layers : int  
        - factor : int  
        - n_heads : int  
        - d_model : int  
        - dropout : float  
        - activation : str  
        - embed : str  
        - down_sampling_layers : int  
        - down_sampling_window : int  
        - batch_size : int  
        - channel_independence : int  
        - decomp_method : str  
        - moving_avg : int  
        - patience : int  
        - use_norm : int  

        See ``pytskit/forecasting/TSB_FCST/configs/model_config.json`` for reference examples.

    dataset_config : dict, optional
        Dataset-level configuration such as frequency or scaling settings.

    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default='none'
        Strategy for sampling input sequences.
    sampling_rate : float, default=1.0
        Fraction of sampled windows when using sampling strategies.
    verbose : bool, default=True
        Whether to print training logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Das, A., Kong, W., Leach, A., Mathur, S. K., Sen, R., & Yu, R. (2023).
           "Long-term Forecasting with TiDE: Time-series Dense Encoder."
           Transactions on Machine Learning Research (TMLR).
           https://openreview.net/forum?id=pCbC3aQB5W
    """

    def __init__(self, 
                 num_features,
                 seq_len=96,
                 pred_len=96, 
                 label_len=0,
                 patch_len=16,
                 device=None, 
                 model_config=None, 
                 dataset_config=None,
                 inverse=False,
                 sampling="none",
                 sampling_rate=1.0,
                 verbose=True,
                 random_state=42):
        
        
        self.num_features = num_features
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.label_len = label_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        # Set default model parameters if none provided
        if model_config is None:
            self.model_config = {
                "model": "TiDE",
                "task_name": "long_term_forecast",
                "num_epochs": 10,
                "learning_rate": 0.1,                    
                "d_ff": 256, 
                "e_layers": 2, 
                "d_layers": 2,   
                "factor": 1, 
                "n_heads": 8,
                "d_model": 256,
                "dropout": 0.3,
                "activation": "gelu",
                "embed": "timeF",
                "down_sampling_layers": 3,
                "down_sampling_window": 2,
                "batch_size": 512,
                "top_k": 5,
                "num_kernels": 6,
                "channel_independence": 1,
                "decomp_method": "moving_avg",
                "moving_avg": 25,
                "patience": 5,
                "use_norm": 1

            }
        else:
            self.model_config = model_config

        if self.seq_len <= 10:
            self.model_config["down_sampling_layers"] = 1
            
        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            print(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.TiDE import Model

        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 1)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            seq_len=self.seq_len,
            label_len=self.seq_len,
            pred_len=self.pred_len,
            patch_len=self.patch_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            d_model=self.model_config["d_model"],
            d_ff=self.model_config["d_ff"],
            e_layers=self.model_config["e_layers"],
            d_layers=self.model_config["d_layers"],
            factor=self.model_config["factor"],
            n_heads=self.model_config["n_heads"],
            dropout=self.model_config["dropout"],
            embed=self.model_config["embed"],
            freq=self.dataset_config["frequency"],
            top_k=self.model_config["top_k"],
            num_kernels=self.model_config["num_kernels"],
            activation=self.model_config["activation"],
            down_sampling_layers=self.model_config["down_sampling_layers"],
            down_sampling_window=self.model_config["down_sampling_window"],
            channel_independence=self.model_config["channel_independence"],
            decomp_method=self.model_config["decomp_method"],
            moving_avg=self.model_config["moving_avg"],
            use_norm=self.model_config["use_norm"],
            # down_sampling_method=self.model_config["down_sampling_method"]
        )
        
        model = Model(configs).to(self.device)
        

        self.scaler = None

        if self.verbose:
            print(f"Model: {model.__class__.__name__}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    