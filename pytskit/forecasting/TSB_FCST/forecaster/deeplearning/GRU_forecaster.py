import torch
import torch.nn as nn
import torch.optim as optim
import time
import numpy as np

from types import SimpleNamespace
from torch.utils.data import DataLoader, TensorDataset

from ...data.data_utils import split_time
from .deeplearning_base import DeepLearningForecaster

from ..base import register

@register("gru")
class GRUForecaster(DeepLearningForecaster):
    """
    GRU — Gated Recurrent Unit model for sequence-to-sequence time series forecasting.

    Overview:
        The GRU is a recurrent neural network architecture designed to efficiently capture 
        temporal dependencies in sequential data. It uses gating mechanisms to regulate the 
        flow of information, enabling stable learning over long sequences while reducing the 
        computational cost relative to LSTM. GRU-based forecasters are widely used as 
        baselines for multivariate and univariate time series prediction.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    label_len : int, default=48
        Length of the decoder input (not always used; depends on implementation).
    pred_len : int, default=96
        Forecast horizon.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects
        "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the GRU model. Supported keys include:
        - model : str  
            Model name, e.g., "GRU".
        - aliases : list of str  
            Optional alternative identifiers for the model.
        - hidden_size : int  
            Dimensionality of the GRU hidden state.
        - num_layers : int  
            Number of stacked GRU layers.
        - learning_rate : float  
        - num_epochs : int  
        - batch_size : int  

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
        Sampling strategy used during dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples used when sampling is enabled.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.
    """
    def __init__(self, 
                 num_features,
                 seq_len=96,
                 label_len=48,
                 pred_len=96, 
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
        self.label_len = label_len
        self.pred_len = pred_len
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
                "model": "GRU",
                "wrapper_function_name": "run_rnn_base",
                "hidden_size": 64,
                "num_layers": 2,
                "learning_rate":0.001,
                "num_epochs": 20,
                "batch_size": 64,
            }
        else:
            self.model_config = model_config

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            print(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.Gru import GRU

        configs = SimpleNamespace(
            
            input_size=self.num_features,
            pred_len=self.pred_len,
            num_classes=self.num_features,
            hidden_size=self.model_config["hidden_size"],
            num_layers=self.model_config["num_layers"],
            
        )
        
        model = GRU(**vars(configs)).to(self.device)
        
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 1)
        self.batch_size = self.model_config.setdefault("batch_size", 64)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')

        self.scaler = None


        if self.verbose:
            print(f"Model: {model.__class__.__name__}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    