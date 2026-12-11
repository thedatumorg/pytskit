import torch
import torch.nn as nn
from types import SimpleNamespace
from ..base import register
from .deeplearning_base import DeepLearningForecaster
from ...models.unitime import UniTime
class UniTimeAdapter(nn.Module):
    def __init__(
        self,
        unitime_core: UniTime,
        seq_len: int,
        stride: int,
        instruct: str,
        device,
        logger=None,
    ):
        super().__init__()
        self.core = unitime_core
        self.seq_len = seq_len
        self.stride = stride
        self.instruct = instruct
        self.logger = logger
        self.device = device
        self.core.to(self.device)
        self.training = False

    def forward(self, batch_x: torch.Tensor, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
        b, t, n = batch_x.shape
        
        if self.training:
            mask = torch.rand((b, t, n)).to(self.device)
            mask[mask < self.core.mask_rate] = 0  # masked
            mask[mask >= self.core.mask_rate] = 1  # remained
            inp = batch_x.masked_fill(mask == 0, 0).to(self.device)
        else:
            inp = batch_x.to(self.device)
            mask = torch.ones((b, t, n)).to(self.device)
        
        data_id = ""
        info = (data_id, self.seq_len, self.stride, self.instruct)
        outputs: torch.Tensor = self.core(info, inp, mask)
        return outputs

FREQ_MAP = {
    'h': 'hour: hour, day, weekday, month',
    't': 'minute: minute, hour, day, weekday, month',
    'min': 'explicit minute',
    '1min': '1 minute',
    '5min': '5 minutes',
    '30min': '30 minutes',
    's': 'second: second, minute, hour, day, weekday, month',
    '4s': '4 seconds',
    '5s': '5 seconds',
    'd': 'day: day, weekday, month',
    'D': 'calendar day',
    'b': 'business day',
    'w': 'week: week, month',
    'W': 'calendar week',
    'W-MON': 'week starting Monday',
    'W-TUE': 'week starting Tuesday',
    'W-WED': 'week starting Wednesday',
    'W-THU': 'week starting Thursday',
    'W-FRI': 'week starting Friday',
    'W-SAT': 'week starting Saturday',
    'W-SUN': 'week starting Sunday',
    'm': 'month: month',
    'M': 'calendar month',
    'MS': 'month start',
    'BMS': 'business month start',
    'Q': 'quarter: quarter',
    'QS': 'quarter start',
    'BQS': 'business quarter start',
    'a': 'annual: year',
    'A': 'calendar year',
    'AS': 'year start',
    'BAS': 'business year start',
    'y': 'alias for annual',
    'Y': 'calendar year',
    'YS': 'year start'
}

@register("unitime")
class UniTimeForecaster(DeepLearningForecaster):
    """
    UniTime — A unified language-empowered model for cross-domain forecasting.

    UniTime leverages large language models (LLMs) to create a unified framework
    capable of generalizing across diverse time-series domains by converting 
    signals into tokenized patch representations.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Context window length.
    pred_len : int, default=96
        Forecasting horizon.
    label_len : int, default=0
        Optional conditioning length (not required for UniTime).
    device : str, optional
        "cuda" or "cpu". Automatically resolved if None.
    model_config : dict, optional
        Dictionary of model hyperparameters. Supported keys include:

        - ``model`` (str): Model name or identifier.
        - ``mask_rate`` (float): Rate of masked tokens for pretraining.
        - ``patch_len`` (int): Length of each patched representation.
        - ``stride`` (int): Stride for patching windows.
        - ``max_token_num`` (int): Maximum sequence tokens for the LLM.
        - ``model_path`` (str): Path to pretrained LLM backbone weights.
        - ``lm_layer_num`` (int): Number of LLM layers to utilize.
        - ``num_epochs`` (int): Training iterations.

        See ``pytskit/forecasting/TSB_FCST/configs/model_config.json`` for examples.
    dataset_config : dict, optional
        Dataset configuration containing keys:

        - ``dataset`` (str): Name or identifier of the dataset.
        - ``frequency`` (str): Sampling frequency (e.g., "Y", "M", "D", "H").

    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default="none"
        Window sampling strategy.
    sampling_rate : float, default=1.0
        Fraction of windows used for training.
    verbose : bool, default=True
        Whether to print training logs.
    random_state : int, default=42
        Seed for reproducibility.

    References
    ----------
    .. [1] Liu, X., Hu, J., Li, Y., Diao, S., Liang, Y., Hooi, B., & Zimmermann, R. (2024).
           "UniTime: A Language-Empowered Unified Model for Cross-Domain Time Series 
           Forecasting." Proceedings of the ACM Web Conference (WWW 2024).
    """

    def __init__(
        self,
        num_features,
        seq_len = 96,
        pred_len = 96,
        label_len = 0,
        device=None,
        model_config=None,
        dataset_config=None,
        inverse=False,
        sampling="none",
        sampling_rate=1.0,
        verbose=True,
        random_state=42,
    ):
        self.num_features = num_features
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        self.device = device
        self.model_config = model_config
        self.dataset_config = dataset_config
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.verbose = verbose
        self.random_state = random_state
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        
        if model_config is None:
            self.model_config = {
                "model": "unitime",
                "task_name": "long_term_forecast",
                "wrapper_function_name": "run_deeplearning_base",
                "num_epochs": 10,
                "learning_rate": 0.0001,
                "mask_rate": 0.2,
                "patch_len": 8,
                "max_token_num": 128,
                "stride": 4,
                "lm_layer_num": 6,
                "lm_ft_type": "full",
                "ts_embed_dropout": 0.1,
                "dec_trans_layer_num": 4,
                "dec_head_dropout": 0.1,
                "batch_size": 32
            }
        else:
            self.model_config = model_config
        
        self.dataset_config = dataset_config or {}
        self.results = None

        if self.seq_len < 10:
     
            self.model_config["mask_rate"] = 0.05
            self.model_config["batch_size"] = 64
            self.model_config["learning_rate"] = 0.00001

        if self.verbose:
            print(f"Using device: {self.device}")

        # Initialize the model
        self.model = self._initialize_model()


    def _initialize_model(self):
        instruct = f"{self.dataset_config['dataset']} data with the frequency in the following format: {FREQ_MAP.setdefault(self.dataset_config['frequency'], self.dataset_config['frequency'])}"
        if self.verbose:
            print(f"the language instruction is: {instruct}")
        self.instruct = instruct

        configs = SimpleNamespace(
            task_name=self.model_config["task_name"],
            num_features=self.num_features,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            label_len=self.label_len,
            model_path=self.model_config["model_path"],
            lm_layer_num=self.model_config["lm_layer_num"],
            lm_ft_type=self.model_config["lm_ft_type"],
            patch_len=self.model_config["patch_len"],
            max_token_num=self.model_config["max_token_num"],
            mask_rate=self.model_config["mask_rate"],
            ts_embed_dropout=self.model_config["ts_embed_dropout"],
            dec_trans_layer_num=self.model_config["dec_trans_layer_num"],
            dec_head_dropout=self.model_config["dec_head_dropout"],
            max_backcast_len=self.seq_len, # reconstruction part
            max_forecast_len=self.pred_len, # forecasting part
            logger=None,
        )

        self.core = UniTime(configs)
        model = UniTimeAdapter(
            unitime_core=self.core,
            seq_len=self.seq_len,
            stride=self.model_config["stride"],
            instruct=self.instruct,
            device=self.device,
            logger=None,
        ).to(self.device)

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

    def _train_epoch(self, model: UniTimeAdapter, train_loader, optimizer, criterion):
        """Train the model for one epoch."""
        model.train()
        epoch_loss = 0
        
        # toggle on training mode
        model.training = True
        
        for _, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):

            # batch_x shape: [batch_size, seq_len, n_vars]
            batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
            batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device)
            batch_x = self._preprocess_batch(batch_x)

            optimizer.zero_grad()
            dec_inp = None
            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            outputs = outputs[:, self.core.max_backcast_len-self.seq_len:
                            self.core.max_backcast_len+self.pred_len, :]

            y_fore = batch_y[:, -self.pred_len:, :] # strip off label_len
            targets = torch.cat([batch_x, y_fore], dim=1)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
    
        # toggle off training mode for validation
        model.training = False
    
        # return both reconstruction and forecasting parts
        return epoch_loss / len(train_loader)
