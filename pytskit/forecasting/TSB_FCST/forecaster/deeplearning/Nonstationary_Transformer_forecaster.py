import torch
import torch.nn as nn
import torch.optim as optim
import time
import numpy as np

from types import SimpleNamespace
from torch.utils.data import DataLoader, TensorDataset

from .deeplearning_base import DeepLearningForecaster

from ..base import register

@register("non_stationary_transformer","nonstationary_transformer", "nonstationarytransformer")
class Nonstationary_Transformer_forecaster(DeepLearningForecaster):
    """
    Non-Stationary Transformer — Transformer architecture with learnable 
    de-stationarization for improved long-term time series forecasting.

    Overview:
        The Non-Stationary Transformer addresses a core challenge in real-world 
        time series—non-stationarity—by introducing learnable projections that 
        adaptively transform input sequences into a more stationary space. 
        These de-stationary modules are integrated into both the attention and 
        feed-forward components, enabling the model to better capture evolving 
        temporal dynamics. The architecture enhances robustness and forecasting 
        accuracy, particularly in long-horizon and distribution-shift scenarios.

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
        Configuration parameters for the Non-Stationary Transformer. Supported keys include:
        - model : str  
            Model identifier, e.g., "non_stationary_transformer".
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - d_model : int  
            Embedding dimension.
        - embed : str  
            Embedding strategy (e.g., "timeF").
        - e_layers : int  
            Number of encoder layers.
        - d_layers : int  
            Number of decoder layers.
        - factor : int  
            Factor used in probabilistic sparse attention.
        - enc_in : int  
            Encoder input dimension.
        - dec_in : int  
            Decoder input dimension.
        - c_out : int  
            Output dimension.
        - des : str  
            Description flag (e.g., "Exp").
        - p_hidden_dims : list of int  
            Hidden dimensions of the de-stationary projection MLP.
        - p_hidden_layers : int  
            Number of hidden layers in the projection network.
        - dropout : float  
        - freq : str  
            Temporal frequency code (e.g., "h").
        - batch_size : int  
        - activation : str  
        - n_heads : int  
            Number of attention heads.
        - d_ff : int  
            Feed-forward network hidden dimension.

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
        Fraction of samples to use when sampling is enabled.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Liu, Y., Wu, H., Wang, J., & Long, M. (2022).
           "Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting."
           Advances in Neural Information Processing Systems (NeurIPS).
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
        
        # Device setup
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))

        # Default model configuration
        self.model_config = model_config or {
            "model": "non_stationary_transformer",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.0001,
            "seq_len": 96,
            "label_len": 48,
            "pred_len": 96,
            "d_model": 512,
            "embed":"timeF",
            "e_layers": 2,
            "d_layers": 1,
            "factor": 3,
            "enc_in": 7,
            "dec_in": 7,
            "c_out": 7,
            "des": "Exp",
            "p_hidden_dims": [256, 256],
            "p_hidden_layers": 2,
            "dropout": 0.1,
            "freq": "h",
            "batch_size": 32,
            "activation": "gelu",
            "n_heads": 8,
            "d_ff": 2048
        }

        self.dataset_config = dataset_config or {}
        self.results = None
        self.model_config["freq"] = dataset_config.get("frequency", "t")


        if self.verbose:
            print(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the Nonstationary_Transformer model."""

        from ...models.Nonstationary_Transformer import Model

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
            p_hidden_dims=self.model_config["p_hidden_dims"],
            p_hidden_layers= self.model_config["p_hidden_layers"],
            embed=self.model_config["embed"],
            device=self.device,
            activation=self.model_config["activation"],
            n_heads=self.model_config["n_heads"],
            d_ff=self.model_config["d_ff"],
            freq=self.model_config["freq"]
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
    