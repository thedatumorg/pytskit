from .statistical_base import StatisticalForecaster

from ..base import register

@register("autoregressive", "auto-regressive", "auto_regressive")
class AutoRegressiveForecaster(StatisticalForecaster):

    """
    AutoRegressive — Autoregressive model for time series forecasting.

    Overview:
        The AutoRegressive (AR) model forecasts future values based on a linear 
        combination of past values (lags). It assumes that the current value of the 
        series correlates with its previous values. This implementation allows for 
        configuration of the number of lags, trend components, and seasonal adjustments.

    Parameters
    ----------
    model_config : dict, optional
        Configuration parameters for the AutoRegressive model. Supported keys include:
        - model : str
            Model identifier, e.g., "autoregressive".
        - aliases : list of str
            Alternative names, e.g., ["auto-regressive", "auto_regressive"].
        - lags : int or list of int
            The number of lags (past observations) to include in the model.
        - trend : str or None
            Trend parameter (e.g., "c" for constant, "t" for linear trend).
        - seasonal : bool
            Whether to include seasonal components.
        - period : int or None
            The seasonal period, if seasonality is enabled.
        - max_seq_len : int
            Maximum length of the input sequence to be used for fitting.
        - min_seq_len : int
            Minimum length of the input sequence required for fitting.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - frequency : str
            Time series frequency indicator (e.g., "Y", "M", "D").
    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default='none'
        Sampling strategy used during training dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples to select when a sampling strategy is used.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    min_seq_len : int, optional
        Minimum sequence length constraint. If provided, overrides default calculations.
    random_state : int, default=42
        Random seed for reproducibility.
    seq_len : int, optional
        Length of the input sequence.
    pred_len : int, optional
        Forecast horizon.
    label_len : int, optional
        Placeholder for compatibility.
    num_features : int, optional
        Number of input features (channels) in each time series.
    device : str, optional
        Device identifier. Generally unused for CPU-bound statistical methods.

    References
    ----------
    .. [1] Box, G. E. P., & Jenkins, G. M. (1970).
       "Time Series Analysis: Forecasting and Control."
       Holden-Day.
    """

    def __init__(self, 
                 model_config=None,
                 dataset_config=None,
                 inverse=False,
                 sampling="none",
                 sampling_rate=1.0,
                 verbose=True,
                 min_seq_len=None, 
                 random_state=42,
                 seq_len=None,
                 pred_len=None,
                 label_len=None,
                 num_features=None,
                 device=None):
        
        self.model_type = "autoregressive"
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.dataset_config = dataset_config
        self.model_config = model_config
        self.freq = dataset_config.get("frequency", "Y")
        self.num_features=num_features

        # Frequency for model updates (default: update after every prediction)
        self.seasonal_period = self._calculate_seaonal_period(self.freq)
        print("Found seasonal period: ", self.seasonal_period)

        # update sequence length for statistical methods
        self.model_config["seasonal_period"] = self.seasonal_period
        self.max_seq_len = self.model_config.setdefault("max_seq_len", 2000) # maximum input length to avoid too long sequence
        self.min_seq_len = self.model_config.setdefault("min_seq_len", None) # minimum input length given seasonality for analysis
        if min_seq_len:
            self.min_seq_len = max(min_seq_len, self.pred_len)
        else:
            self.min_seq_len = self.pred_len

        # initialize model
        self._initialize_model()    
    
        self.model = None
        self.model_fit = None
        self.scaler = None
        self.results = None
        # Store the historical data for updating
        self.historical_data = None
