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

@register("fedformer")
class FedFormerForecaster(DeepLearningForecaster):
    """
    FEDformer — Frequency-Enhanced Decomposed Transformer for long-term time series forecasting.

    Overview:
        FEDformer improves long-horizon forecasting by combining series decomposition 
        with frequency-domain attention. It decomposes input sequences into trend and 
        seasonal components, applies Frequency Enhanced Attention (FEA) to capture 
        dominant periodic structures, and leverages reduced attention complexity 
        for improved efficiency over standard Transformers.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, optional
        Number of past steps given to the decoder. Must be positive; if it is
        None or 0, half of `seq_len` is used.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects
        "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the FEDformer model. Supported keys include:
        - model : str  
            Model identifier, e.g., "fedformer".
        - task_name : str  
            Forecasting task type.
        - num_epochs : int  
            Number of training epochs.
        - label_len : float  
            Fraction of the encoder sequence length used by the model.
        - learning_rate : float  
            Learning rate for optimization.
        - e_layers : int  
            Number of encoder layers.
        - d_layers : int  
            Number of decoder layers.
        - factor : int  
            Factor used internally for attention reduction.
        - enc_in : int  
            Encoder input dimension.
        - dec_in : int  
            Decoder input dimension.
        - c_out : int  
            Output dimension.
        - d_model : int  
            Hidden dimension of the model.
        - d_ff : int  
            Hidden dimension of the feed-forward layers.
        - batch_size : int  
            Training batch size.
        - n_heads : int  
            Number of attention heads.
        - moving_avg : int  
            Window size for decomposition.
        - dropout : float  
            Dropout rate.
        - embed : str  
            Embedding strategy (e.g., "timeF").
        - activation : str  
            Activation function (e.g., "gelu").
        - top_k : int  
            Number of dominant frequency components selected in frequency attention.
        - freq : str  
            Time series frequency indicator (e.g., "h").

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
        Sampling strategy used in dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples to use when sampling is enabled.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Zhou, T., Ma, Z., Wen, Q., Wang, X., Sun, L., & Jin, R. (2022).
       "FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting."
       Proceedings of the 39th International Conference on Machine Learning (ICML), Baltimore, Maryland.
    """
    def __init__(self, 
                 num_features,
                 seq_len=96,
                 pred_len=96, 
                 label_len=None,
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
        self.label_len = label_len or seq_len // 2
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
                "model": "fedformer",
                "task_name": "long_term_forecast",
                "num_epochs": 10,
                "learning_rate": 0.0001,
                "e_layers": 2,
                "d_layers": 1,
                "factor": 3,
                "enc_in": 7,
                "dec_in": 7,
                "c_out": 7,
                "d_model": 512,
                "d_ff": 2048,
                "batch_size": 32,
                "n_heads": 8,
                "moving_avg": 25,
                "dropout": 0.1,
                "embed": "timeF",
                "activation": "gelu",
                "top_k": 5,
                "freq": "h",
            }
        else:
            self.model_config = model_config

        self.dataset_config = dataset_config

        self.model_config["freq"] = dataset_config.get("frequency", "t")
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            print(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.FEDformer import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            d_model=self.model_config["d_model"],
            d_ff=self.model_config["d_ff"],
            e_layers=self.model_config["e_layers"],
            d_layers=self.model_config["d_layers"],
            n_heads=self.model_config["n_heads"],
            moving_avg=self.model_config["moving_avg"],
            dropout=self.model_config["dropout"],
            factor=self.model_config["factor"],
            embed=self.model_config["embed"],
            activation=self.model_config["activation"],
            top_k=self.model_config["top_k"],
            freq=self.model_config["freq"],
            device=self.device,
        )
        
        model = Model(configs).to(self.device)
        
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 1)
        self.batch_size = self.model_config.setdefault("batch_size", 32)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')

        self.scaler = None

        if self.verbose:
            print(f"Model: {model.__class__.__name__}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    