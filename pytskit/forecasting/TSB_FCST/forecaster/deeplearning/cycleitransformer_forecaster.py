import torch
import torch.nn as nn
import torch.optim as optim
import time
import copy
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

from types import SimpleNamespace
from torch.utils.data import DataLoader, TensorDataset

from ...data.data_utils import split_time
from ...data.dataset import DeepLearningTimeSeriesDataset

from ...utils.utils import long_to_wide, wide_to_long, detect_format
from .deeplearning_base import DeepLearningForecaster
from .cyclenet_forecaster import CycleNetForecaster

from ..base import register

@register("cycleitransformer", "cycle_itransformer")
class CycleiTransformerForecaster(CycleNetForecaster):
    """
    Cycle-iTransformer — CycleNet variant using a Transformer backbone for multivariate forecasting.

    Overview:
    Cycle-iTransformer extends the CycleNet architecture with a Transformer encoder 
    to model cyclic and long-range temporal dependencies. It integrates feature 
    normalization, cyclic mixing, and attention-based temporal representation 
    learning, providing a flexible backbone for multivariate forecasting tasks.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Placeholder for compatibility with encoder–decoder interfaces.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects 
        "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the Cycle-iTransformer model. Supported keys include:
        - model : str  
        - model_type : str  
        - output_attention : bool  
        - d_model : int  
        - d_ff : int  
        - use_revin : bool  
        - dropout : float  
        - e_layers : int  
        - embed : str  
        - activation : str  
        - factor : int  
        - n_heads : int  
        - batch_size : int  
        - num_epochs : int  
        - learning_rate : float  

        See ``pytskit/forecasting/TSB_FCST/configs/model_config.json``  
        for an example configuration.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
        - frequency : str  
    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default='none'
        Sampling strategy used during training dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples to select when a sampling strategy is used.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Lin, S., Lin, W., Hu, X., Wu, W., Mo, R., & Zhong, H. (2024). 
           "CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns." 
           Thirty-eighth Conference on Neural Information Processing Systems (NeurIPS).
    """
    def __init__(self, 
                 num_features,
                 seq_len=96,
                 pred_len=96, 
                 label_len=0,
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
                "model": "cycleitransformer",
                "wrapper_function_name": "run_cycle_base",
                "model_type": "mlp", 
                "d_model": 512,
                "use_revin": True,
                "batch_size": 16,
                "num_epochs": 30,
                "learning_rate": 0.0001
            }
        else:
            self.model_config = model_config

        self.dataset_config = dataset_config


        # calculate cycle based on frequency
        self.freq = self.dataset_config.setdefault("frequency", 't')
        self.cycle = self._calculate_seaonal_period(self.freq)
        print("Found seasonal period (cycle): ", self.cycle)

        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            print(f"Using device: {self.device}")

        self.model = self._initialize_model()

    def _calculate_seaonal_period(self, freq):

        freq = freq.upper()
        if freq == "H":
            seasonal_period = 24
        elif freq == "D":
            seasonal_period = 7
        elif freq in ["MS", "M"]:
            seasonal_period = 12
        elif freq in ["Q", "QS"]:
            seasonal_period = 4
        else:
            seasonal_period = 1

        return seasonal_period
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.CycleiTransformer import Model

        configs = SimpleNamespace(
  
            seq_len=self.seq_len,
            label_len=self.seq_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            use_revin=self.model_config.setdefault("use_revin", True),
            model_type=self.model_config.setdefault("model_type", "mlp"),
            d_model=self.model_config.setdefault("d_model", 64),
            output_attention=self.model_config.setdefault("output_attention", False),
            e_layers=self.model_config.setdefault("e_layers", 2),
            dropout=self.model_config.setdefault("dropout", 0.1),
            factor=self.model_config.setdefault("factor", 1),
            embed=self.model_config.setdefault("embed", 'timeF'),
            n_heads=self.model_config.setdefault("n_heads", 8),
            activation=self.model_config.setdefault("activation", 'gelu'),
            d_ff=self.model_config.setdefault("d_ff", 512),
            freq=self.freq,
            cycle=self.cycle

        )
        
        model = Model(configs).to(self.device)
        
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 1)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
        self.patience = self.model_config.setdefault("patience", 3)

        self.scaler = None

        if self.verbose:
            print(f"Model: {model.__class__.__name__}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    