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

@register("lstm")
class LSTMForecaster(DeepLearningForecaster):
    """
    LSTM — Long Short-Term Memory network for sequence-to-sequence time series forecasting.

    Overview:
        LSTM is a recurrent neural network architecture designed to capture both long-term 
        and short-term temporal dependencies using input, output, and forget gates. 
        Its memory cell structure enables stable gradient propagation, making LSTM models 
        effective for forecasting tasks involving nonlinear or long-horizon temporal patterns.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    label_len : int, default=48
        Optional conditioning length used by certain sequence-to-sequence LSTM designs.
    pred_len : int, default=96
        Forecast horizon.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects
        "cuda" when available, otherwise defaults to "cpu".

    model_config : dict, optional
        Configuration parameters for the LSTM model. Supported keys include:
        - model : str  
            Model identifier, e.g., "LSTM".
        - hidden_size : int  
            Dimensionality of LSTM hidden states.
        - num_layers : int  
            Number of stacked LSTM layers.
        - num_fc_layers : int  
            Number of fully connected layers after the LSTM encoder.
        - learning_rate : float  
        - num_epochs : int  
        - patience : int  
            Early stopping patience.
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
        Sampling strategy used during training dataset construction.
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
                "model": "LSTM",
                "wrapper_function_name": "run_rnn_base",
                "hidden_size": 64,
                "num_layers": 2,
                "learning_rate":0.001,
                "num_epochs": 20,
                "batch_size": 64,
                "num_fc_layers": 2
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

        from ...models.Lstm import LSTM

        configs = SimpleNamespace(
            
            input_size=self.num_features,
            pred_len=self.pred_len,
            num_classes=self.num_features,
            hidden_size=self.model_config["hidden_size"],
            num_layers=self.model_config["num_layers"],
            
        )
        
        model = LSTM(**vars(configs)).to(self.device)
        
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
    