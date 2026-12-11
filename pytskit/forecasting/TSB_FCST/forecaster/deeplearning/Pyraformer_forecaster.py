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

@register("pyraformer")
class Pyraformer_forecaster(DeepLearningForecaster):
    """
    Pyraformer — Low-complexity pyramidal attention model for long-range 
    time series forecasting.

    Overview:
        Pyraformer introduces a pyramidal attention mechanism designed to reduce 
        the quadratic cost of full self-attention while maintaining strong modeling 
        capacity for long-range temporal dependencies. The architecture constructs a 
        hierarchical pyramid of coarse-to-fine attention pathways, enabling efficient 
        receptive field expansion and long-horizon forecasting with significantly 
        reduced memory and computational overhead. Pyraformer achieves competitive 
        performance while scaling efficiently to long input sequences.

    Parameters
    ----------
    num_features : int
        Number of input channels in the multivariate time series.
    seq_len : int, default=96
        Length of the input context window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for API compatibility; Pyraformer does not explicitly use decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects
        "cuda" when available, otherwise defaults to "cpu".

    model_config : dict, optional
        Configuration parameters for the Pyraformer model. Supported keys include:
        - model : str  
            Model identifier, e.g., "pyraformer".
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - d_model : int  
            Hidden dimension of attention and feed-forward layers.
        - e_layers : int  
            Number of encoder layers.
        - d_layers : int  
            Number of decoder layers.
        - factor : int  
            Factor used in sparse attention mechanisms.
        - dropout : float  
        - batch_size : int  
        - d_ff : int  
            Feed-forward network dimension.
        - n_heads : int  
            Number of attention heads.
        - features : str  
            Feature mode, e.g., "M" for multivariate.
        - embed : str  
            Embedding strategy (e.g., "timeF").
        - enc_in : int  
            Encoder input dimension.
        - dec_in : int  
            Decoder input dimension.
        - c_out : int  
            Output dimension.

        See ``pytskit/forecasting/TSB_FCST/configs/model_config.json``  
        for an example configuration.

    dataset_config : dict, optional
        Dataset parameters such as dataset name and temporal frequency.

    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default='none'
        Sampling strategy applied during dataset construction.
    sampling_rate : float, default=1.0
        Proportion of samples used when sampling is enabled.
    verbose : bool, default=True
        Whether to show training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Liu, S., Yu, H., Liao, C., Li, J., Lin, W., Liu, A. X., & Dustdar, S. (2022).
           "Pyraformer: Low-Complexity Pyramidal Attention for Long-Range Time Series 
           Modeling and Forecasting." International Conference on Learning Representations (ICLR).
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
            "model": "pyraformer",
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
            "dropout": 0.1,
            "batch_size": 32,
            "d_ff": 2048,
            "n_heads": 8,
            "features": "M",
            "embed": "timeF",
            "enc_in": 7,
            "dec_in": 7,
            "c_out": 7
        }

        self.model_config['freq'] = dataset_config['frequency']

        if self.pred_len < 20:
            self.model_config['task_name'] = "short_term_forecast"

        self.dataset_config = dataset_config or {}
        self.results = None

        if self.verbose:
            print(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the Pryaformer model."""

        from ...models.Pyraformer import Model

        self.learning_rate = self.model_config.setdefault("learning_rate", 0.0001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 32)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')

        configs = SimpleNamespace(
            task_name=self.model_config["task_name"],
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            d_model=self.model_config["d_model"],
            e_layers=self.model_config["e_layers"],
            d_layers=self.model_config["d_layers"],
            dropout=self.model_config["dropout"],
            factor=self.model_config["factor"],
            embed=self.model_config["embed"],
            d_ff=self.model_config["d_ff"],
            window_size=self.model_config.get("window_size", None),
            n_heads=self.model_config["n_heads"],
            device=self.device,
            freq=self.model_config["freq"]
        )

        model = Model(configs).to(self.device)

        self.scaler = None

        if self.verbose:
            print(f"Model: {model.__class__.__name__}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
