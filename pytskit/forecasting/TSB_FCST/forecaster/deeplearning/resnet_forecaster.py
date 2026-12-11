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

@register("resnet")
class ResNetForecaster(DeepLearningForecaster):
    """
    ResNet — Deep residual network adapted for time series forecasting.

    Overview:
        ResNet introduces *residual connections* that allow layers to learn 
        modifications to an identity mapping rather than full transformations. 
        This alleviates the degradation problem encountered in very deep neural 
        networks and enables stable optimization of architectures with dozens 
        or even hundreds of layers.

        For time series forecasting, a ResNet-style model applies stacked 
        convolutional or feed-forward residual blocks to extract hierarchical 
        temporal features. The residual pathways improve gradient flow, enhance 
        feature reuse, and support deeper architectures that capture more complex 
        temporal dynamics.

    Parameters
    ----------
    num_features : int
        Number of input channels in the time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for API compatibility.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects 
        "cuda" when available, otherwise defaults to "cpu".

    model_config : dict, optional
        Configuration parameters for the ResNet model. Supported keys include:
        - model : str  
            Model identifier, e.g., "resnet".
        - num_layers : int  
            Depth of the ResNet architecture (e.g., 18, 34, 50, 101).
        - batch_size : int  
        - learning_rate : float  

        See ``pytskit/forecasting/TSB_FCST/configs/model_config.json``  
        for example configurations.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
        - frequency : str  

    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default='none'
        Sampling mode used for constructing training examples.
    sampling_rate : float, default=1.0
        Proportion of samples selected during sampling.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] He, K., Zhang, X., Ren, S., & Sun, J. (2016).
           "Deep Residual Learning for Image Recognition."
           Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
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
        
        require_model("ResNet (forecasting)")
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
                "model": "resnet",
                "num_layers": 50,
                "batch_size": 32,
                "learning_rate": 0.001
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

        from ...models.resnet import Model

        configs = SimpleNamespace(
            in_channels=self.num_features,
            seq_length=self.seq_len,
            num_layers=self.model_config.get("num_layers", 50),
            pred_len=self.pred_len,
            
        )
        
        model = Model(**vars(configs)).to(self.device)
        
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
    