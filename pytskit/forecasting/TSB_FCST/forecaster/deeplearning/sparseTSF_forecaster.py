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

@register("sparsetsf", "sparse_tsf")
class SparseTSFForecaster(DeepLearningForecaster):
    """
    SparseTSF — Ultra-lightweight sparse modeling framework for long-term 
    time series forecasting.

    Overview:
        SparseTSF is designed to model long-term temporal dependencies using 
        *extremely parameter-efficient* architectures (≈1k parameters).  
        Instead of relying on deep attention stacks or heavy feed-forward layers,  
        SparseTSF leverages sparse linear operators, periodic decomposition, and 
        lightweight feature mixing to achieve competitive forecasting performance 
        with minimal computational overhead.

        This makes SparseTSF highly suitable for low-resource environments, 
        high-frequency data, or large-scale deployments where memory and inference 
        speed are critical. The model can optionally integrate RevIN normalization 
        and supports different backbone types (e.g., linear or lightweight attention).

    Parameters
    ----------
    num_features : int
        Number of input channels in the time series.
    seq_len : int, default=96
        Input sequence length.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for compatibility with encoder–decoder APIs.
    device : str, optional
        Computing device such as "cuda" or "cpu". If None, selects "cuda" when 
        available; otherwise defaults to "cpu".

    model_config : dict, optional
        Configuration parameters for the SparseTSF model. Supported keys include:
        - model : str  
            Model identifier, e.g., "sparse_tsf".
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - e_layers : int  
            Number of encoder layers.
        - d_layers : int  
            Number of decoder layers.
        - factor : int  
            Sampling or scaling factor.
        - enc_in : int  
        - dec_in : int  
        - c_out : int  
            Output dimension.
        - d_model : int  
            Hidden model dimension.
        - period_len : int  
            Period length for periodic decomposition.
        - d_ff : int  
            Feed-forward expansion dimension.
        - des : str  
        - batch_size : int  
        - n_heads : int  
        - dropout : float  
        - model_type : str  
            Backbone type, e.g., "linear".
        - freq : str  
            Time series frequency (e.g., "h").
        - use_revin : bool  
            Whether to use RevIN normalization.

        See ``pytskit/forecasting/TSB_FCST/configs/model_config.json``  
        for example configurations.

    dataset_config : dict, optional  
        Dataset-level parameters such as name and sampling frequency.

    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default='none'
        Sampling strategy for training window construction.
    sampling_rate : float, default=1.0
        Percentage of samples retained during sampling.
    verbose : bool, default=True
        Whether to show training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Lin, S., Lin, W., Wu, W., Chen, H., & Yang, J. (2024).
           "SparseTSF: Modeling Long-term Time Series Forecasting with 1k Parameters."
           Forty-first International Conference on Machine Learning (ICML).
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
                "model": "sparse_tsf",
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
                "period_len": 12,
                "d_ff": 2048,
                "des": 'Exp', 
                "batch_size": 16,
                "n_heads": 8,
                "dropout": 0.1,
                "model_type": "linear",  # or 'mlp'
                "freq": "h",
                "use_revin": True,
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

        from ...models.SparseTSF import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            d_model=self.model_config["d_model"],
            period_len=self.model_config["period_len"],
            d_ff=self.model_config["d_ff"],
            model_type=self.model_config["model_type"],
            e_layers=self.model_config["e_layers"],
            d_layers=self.model_config["d_layers"],
            n_heads=self.model_config["n_heads"],
            dropout=self.model_config["dropout"],
            factor=self.model_config["factor"],
            use_revin=self.model_config["use_revin"],
            device=self.device,
        )
        
        model = Model(configs).to(self.device)
        
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 1)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.model_config.setdefault("freq", "h")

        self.scaler = None

        if self.verbose:
            print(f"Model: {model.__class__.__name__}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    