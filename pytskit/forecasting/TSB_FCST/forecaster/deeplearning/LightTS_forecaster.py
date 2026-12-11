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

@register("lightts", "light_ts")
class LightTS_forecaster(DeepLearningForecaster):
    """
    LightTS — Lightweight MLP-based forecasting model with sampling-oriented design.

    Overview:
        LightTS introduces a sampling-oriented multilayer perceptron (MLP) architecture 
        to reduce computational overhead in multivariate time series forecasting. 
        By selectively sampling informative temporal segments and applying efficient 
        linear projections, LightTS achieves strong long-horizon forecasting performance 
        while significantly reducing model complexity. The framework emphasizes speed, 
        scalability, and practical deployment efficiency.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Placeholder for compatibility; LightTS does not require decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects
        "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the LightTS model. Supported keys include:
        - model : str  
            Model identifier, e.g., "light_ts".
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - seq_len : int  
            Training sequence length.
        - label_len : int  
            Length used for model conditioning.
        - pred_len : int  
            Forecast horizon.
        - d_model : int  
            Hidden dimension of MLP layers.
        - e_layers : int  
            Number of encoder layers.
        - d_layers : int  
            Number of decoder layers.
        - factor : int  
            Sampling factor.
        - enc_in : int  
            Encoder input dimension.
        - dec_in : int  
            Decoder input dimension.
        - c_out : int  
            Output dimension.
        - dropout : float  
        - batch_size : int  
        - chunk_size : int  
            Segment size used for sampling-oriented MLP processing.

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

    References
    ----------
    .. [1] Zhang, T., Zhang, Y., Cao, W., Bian, J., Yi, X., Zheng, S., & Li, J. (2022).
           "Less Is More: Fast Multivariate Time Series Forecasting with Light 
           Sampling-Oriented MLP Structures." arXiv:2207.01186.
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

        # Device setup
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))

        # Default model configuration
        self.model_config = model_config or {
            "model": "light_ts",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.0001,
            "seq_len": 96,
            "label_len": 48,
            "pred_len": 96,
            "d_model": 512,
            "e_layers": 2,
            "d_layers": 1,
            "factor": 3,
            "enc_in": 7,
            "dec_in": 7,
            "c_out": 7,
            "dropout": 0.1,
            "batch_size": 32,
            "chunk_size": 24
        }

        self.dataset_config = dataset_config or {}
        self.results = None
        self.model_config["freq"] = dataset_config.get("frequency", "t")

        if self.verbose:
            print(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the LightTS model."""

        from ...models.LightTS import Model

        configs = SimpleNamespace(
            task_name=self.model_config["task_name"],
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            d_model=self.model_config["d_model"],
            e_layers=self.model_config["e_layers"],
            d_layers=self.model_config["d_layers"],
            dropout=self.model_config["dropout"],
            factor=self.model_config["factor"],
            freq=self.model_config["freq"],
            chunk_size=self.model_config["chunk_size"],
            device=self.device
        )

        model = Model(configs).to(self.device)

        # Training parameters
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 1)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')

        self.scaler = None

        if self.verbose:
            print(f"Model: {model.__class__.__name__}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
