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

@register("timellm", "time_llm")
class TimeLLMForecaster(DeepLearningForecaster):
    """
    Time-LLM — Reprogramming large language models for time series forecasting.

    Overview:
        Time-LLM adapts pretrained large language models (LLMs), such as BERT-based or GPT-style architectures, for time series forecasting by reprogramming numerical time-series patches into token embeddings and injecting domain-level prompts that guide the LLM toward temporal reasoning. Through patchization, lightweight adaptation layers, and prompt-based conditioning, Time-LLM leverages pretrained language-model knowledge to achieve strong performance with minimal task-specific training.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Length of historical input window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Placeholder for compatibility.
    device : str, optional
        Device string such as "cuda" or "cpu".

    model_config : dict, optional
        Hyperparameter dictionary supporting keys such as:
        - model : str  
        - aliases : list  
        - num_epochs : int  
        - learning_rate : float  
        - d_ff : int  
        - d_model : int  
        - llm_layers : int  
        - train_epochs : int  
        - batch_size : int  
        - patch_len : int  
        - stride : int  
        - llm_dim : int  
        - llm_model : str  
        - prompt_domain : int  
        - dropout : float  
        - n_heads : int  

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
            Dataset name or identifier.
        - frequency : str  
            Sampling frequency (e.g., "Y", "M", "D", "H").

    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default="none"
        Sampling strategy for generating training windows.
    sampling_rate : float, default=1.0
        Fraction of windows to use when sampling.
    verbose : bool, default=True
        Whether to print training logs.
    random_state : int, default=42
        Random seed.

    References
    ----------
    .. [1] Jin, M., Wang, S., Ma, L., Chu, Z., Zhang, J. Y., Shi, X., Chen, P.-Y.,
           Liang, Y., Li, Y.-F., Pan, S., & Wen, Q. (2024).
           *Time-LLM: Time series forecasting by reprogramming large language models.*  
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
                "model": "TimeLLM",
                "task_name": "long_term_forecast",
                "num_epochs": 100,
                "learning_rate": 0.01,                    
                "d_ff": 128, 
                "d_model": 32,
                "llm_layers": 32,
                "batch_size": 24,
                "patch_len": 16,
                "stride": 8,
                "llm_dim": 768,
                "llm_model": "GPT2",
                "prompt_domain": 0,
                "dropout": 0.1,
                "n_heads": 8
            }
        else:
            self.model_config = model_config

        if self.seq_len <= 32:
            self.model_config["patch_len"] = 1
            self.model_config["stride"] = 1

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            print(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 1)
        self.batch_size = self.model_config.setdefault("batch_size", 16)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')

        from ...models.TimeLLM import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            seq_len=self.seq_len,
            label_len=self.pred_len, #self.seq_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            d_ff=self.model_config["d_ff"],
            llm_dim=self.model_config["llm_dim"],
            patch_len=self.model_config["patch_len"],
            stride=self.model_config["stride"],
            llm_model=self.model_config["llm_model"],
            llm_layers=self.model_config["llm_layers"],
            prompt_domain=self.model_config["prompt_domain"],
            dropout=self.model_config["dropout"],
            d_model=self.model_config["d_model"],
            n_heads=self.model_config["n_heads"]
        )
        

        print(configs)

        model = Model(configs).to(self.device)
        

        self.scaler = None

        if self.verbose:
            print(f"Model: {model.__class__.__name__}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    