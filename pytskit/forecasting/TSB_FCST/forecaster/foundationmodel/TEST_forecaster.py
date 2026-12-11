from pytskit._not_included import require_model
import torch
import torch.nn as nn
from types import SimpleNamespace
from ..base import register
from .deeplearning_base import DeepLearningForecaster


class TESTAdapter(nn.Module):
    """
    Adapter wrapper for the TEST model to align with the forecasting framework.
    Mirrors the GPT4TSAdapter structure for compatibility.
    """

    def __init__(self, test_model):
        super().__init__()
        self.test_model = test_model
        self._itr = 0

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        out = self.test_model(x_enc, self._itr)
        self._itr += 1
        return out


@register("test")
class TESTForecaster(DeepLearningForecaster):
    """
    TEST — Text Prototype Aligned Embedding to activate LLMs for time series forecasting.

    Overview:
        TEST is a recent framework that leverages pretrained large language models
        (LLMs) for time series forecasting by aligning time-series patch embeddings
        with **text prototypes**. Instead of relying solely on numerical patterns,
        TEST injects semantic prior knowledge from natural-language descriptions,
        enabling LLMs to better understand temporal behaviors.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Length of historical context.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Unused (included for API compatibility).
    device : str, optional
        "cuda" or "cpu".

    model_config : dict, optional
        Configuration parameters controlling TEST behavior. Supported keys include:
        - model : str  
        - is_gpt : bool  
        - pretrain : bool  
        - freeze : bool  
        - use_encoder : bool  
        - stride : int  
        - patch_size : int  
        - d_model : int  
        - gpt_layers : int  
        - num_epochs : int  
        - batch_size : int  
        - patience : int  
        - learning_rate : float  

        See ``model_config.json`` for examples.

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
        Sampling strategy for training windows.
    sampling_rate : float, default=1.0
        Fraction of sampled windows.
    verbose : bool, default=True
        Whether to print logs.
    random_state : int, default=42
        Reproducibility seed.

    References
    ----------
    .. [1] Sun, C., Li, H., Li, Y., & Hong, S. (2024).
           *TEST: Text Prototype Aligned Embedding to Activate LLM's Ability for Time Series.*  
           International Conference on Learning Representations (ICLR).  
           https://openreview.net/forum?id=Tuh4nZVb0g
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
        

        require_model("TEST")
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

        # Default model parameters
        if model_config is None:
            self.model_config = {
                "model": "test",
                "task_name": "long_term_forecast",
                "num_epochs": 10,
                "learning_rate": 1e-3,
                "batch_size": 32,
                "seq_len": seq_len,
                "pred_len": pred_len,
                "patch_size": 16,
                "stride": 8,
                "d_model": 768,
                "gpt_layers": 6,
                "is_gpt": True,
                "pretrain": False,
                "freeze": False,
                "gpu": "0",
                "use_encoder": True,
                "dropout": 0.1,
            }
        else:
            self.model_config = model_config

        self.dataset_config = dataset_config
        self.results = None

        if self.verbose:
            print(f"Using device: {self.device}")

        # Initialize the model
        self.model = self._initialize_model()

    def _initialize_model(self):
        """Create and initialize the TEST model instance."""

        from ...models.TEST import TEST

        configs = SimpleNamespace(
            task_name=self.model_config["task_name"],
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            patch_size=self.model_config.get("patch_size", 16),
            stride=self.model_config.get("stride", 8),
            d_model=self.model_config.get("d_model", 768),
            gpt_layers=self.model_config.get("gpt_layers", 6),
            is_gpt=self.model_config.get("is_gpt", True),
            pretrain=self.model_config.get("pretrain", False),
            freeze=self.model_config.get("freeze", False),
            gpu=str(self.device.index) if self.device.type == 'cuda' else '-1',
            use_encoder=self.model_config.get("use_encoder", True),
            dropout=self.model_config.get("dropout", 0.1),
            device=self.device
        )

        # Initialize model
        model_backbone = TEST(configs).to(self.device)
        model = TESTAdapter(model_backbone).to(self.device)

        # Training hyperparameters
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 32)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 'h')

        self.scaler = None

        if self.verbose:
            print(f"Model: {model.__class__.__name__}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model