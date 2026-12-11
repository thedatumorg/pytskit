from pytskit._not_included import require_model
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

@register("simmtm", "sim_mtm")
class SimMTMForecaster(DeepLearningForecaster):
    """
    SimMTM — Simple pre-training framework for masked time-series modeling.

    SimMTM is adapted here for fine-tuning on downstream forecasting tasks.
    The model learns robust temporal representations by reconstructing masked 
    segments of the input sequence, enabling strong generalization.

    Parameters
    ----------
    num_features : int
        Number of input channels in the time series.
    seq_len : int, default=96
        Length of the input sequence used during fine-tuning.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for compatibility; forecasting mode does not explicitly require 
        decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, selects "cuda" when 
        available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the SimMTM forecasting model. Supported 
        keys include:

        - ``model`` (str): Model identifier, e.g., "sim_mtm".
        - ``task_name`` (str): Typically "finetune" for downstream forecasting.
        - ``e_layers`` (int): Number of encoder layers.
        - ``d_layers`` (int): Number of decoder layers.
        - ``d_model`` (int): Hidden dimension of Transformer layers.
        - ``n_heads`` (int): Number of attention heads.
        - ``d_ff`` (int): Dimension of feed-forward sublayers.
        - ``dropout`` (float): Dropout rate.
        - ``embed`` (str): Embedding strategy (e.g., "timeF").
        - ``batch_size`` (int): Training batch size.

        See ``pytskit/forecasting/TSB_FCST/configs/model_config.json`` 
        for an example configuration.
    dataset_config : dict, optional  
        Dataset metadata such as dataset name and frequency.
    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default='none'
        Sampling strategy for constructing training windows.
    sampling_rate : float, default=1.0
        Fraction of samples to use during sampling.
    verbose : bool, default=True
        Whether to print logs during training and evaluation.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Dong, J., Wu, H., Zhang, H., Zhang, L., Wang, J., & Long, M. (2023).
           "SimMTM: A Simple Pre-Training Framework for Masked Time-Series Modeling."
           Advances in Neural Information Processing Systems (NeurIPS).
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
        
        require_model("SimMTM")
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
            self.model_config ={
                "model": "sim_mtm",
                "task_name": "long_term_forecast",
                "e_layers": 2,
                "d_layers": 2,
                "num_epochs": 10,
                "d_model": 128,
                "n_heads": 8,
                "d_ff": 256,
                "dropout": 0.1,
                "num_layers": 4,
                "factor": 5,
                "activation": "gelu",
                "embed": "timeF",
                "head_dropout": 0.1,
                "batch_size": 16,
                "freq": "h",
                "top_k": 5,
            }
        else:
            self.model_config = model_config

        self.dataset_config = dataset_config
        self.model_config['freq'] = dataset_config['frequency']

        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            print(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.SimMTM import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            e_layers=self.model_config['e_layers'],
            d_layers=self.model_config['d_layers'],
            d_model=self.model_config['d_model'],
            n_heads=self.model_config['n_heads'],
            d_ff=self.model_config['d_ff'],
            dropout=self.model_config['dropout'],
            num_layers=self.model_config['num_layers'],
            factor=self.model_config['factor'],
            activation=self.model_config['activation'],
            embed=self.model_config['embed'],
            head_dropout=self.model_config['head_dropout'],
            freq=self.model_config['freq'],
            top_k=self.model_config['top_k'],      
            output_attention=self.model_config.get('output_attention', False),      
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
    