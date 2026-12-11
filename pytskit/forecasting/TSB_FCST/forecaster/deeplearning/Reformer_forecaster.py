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

@register("reformer")
class ReformerForecaster(DeepLearningForecaster):
    """
    Reformer — Efficient Transformer architecture using LSH attention and reversible layers
    for long-range time series forecasting.

    Overview:
        Reformer addresses the quadratic complexity of standard Transformers by introducing 
        two key innovations:
        
        (1) **Locality-Sensitive Hashing (LSH) Attention**, which approximates full 
            self-attention in sub-quadratic time by grouping similar keys and queries.
        (2) **Reversible Residual Layers**, which enable memory-efficient training by 
            reconstructing activations in the backward pass rather than storing them.  
        
        These mechanisms allow Reformer to scale to very long sequences while maintaining 
        strong modeling performance, making it suitable for long-term time series forecasting 
        where efficiency and memory usage are critical.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input context window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for compatibility; Reformer does not use decoder label sequences.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects
        "cuda" when available, otherwise defaults to "cpu".

    model_config : dict, optional
        Configuration parameters for the Reformer model. Supported keys include:
        - model : str  
            Model identifier, e.g., "reformer".
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - e_layers : int  
            Number of encoder layers.
        - d_layers : int  
            Number of decoder layers (for API compatibility).
        - factor : int  
            ProbSparse / sampling factor.
        - enc_in : int  
        - dec_in : int  
        - c_out : int  
            Output dimension.
        - d_model : int  
        - d_ff : int  
        - batch_size : int  
        - n_heads : int  
            Number of self-attention heads.
        - moving_avg : int  
            Decomposition moving average window.
        - dropout : float  
        - embed : str  
            Embedding strategy (e.g., "timeF").
        - activation : str  
            Activation function, e.g., "gelu".
        - top_k : int  
            Used in frequency selection modules.
        - freq : str  
            Time series frequency code (e.g., "h").
        - distil : bool  
            Whether to apply series distillation.

        See ``pytskit/forecasting/TSB_FCST/configs/model_config.json``  
        for example configurations.

    dataset_config : dict, optional  
        Dataset parameters including dataset name and frequency.

    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default='none'
        Strategy for sampling training data.
    sampling_rate : float, default=1.0
        Proportion of samples used during sampling.
    verbose : bool, default=True
        Whether to output logs during training and inference.
    random_state : int, default=42
        Random seed ensuring reproducibility.

    References
    ----------
    .. [1] Kitaev, N., Kaiser, Ł., & Levskaya, A. (2020).
           "Reformer: The Efficient Transformer."
           International Conference on Learning Representations (ICLR).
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
                "model": "reformer",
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
                "distil": True,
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

        from ...models.Reformer import Model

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
            distil=self.model_config["distil"],
            device=self.device,
        )
        
        model = Model(configs).to(self.device)
        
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
    