from .statistical_base import StatisticalForecaster
from ..base import register

@register("autoces", "auto_ces")
class AutoCESForecaster(StatisticalForecaster):

    """
    AutoCES — Automatic Complex Exponential Smoothing for time series forecasting.

    Overview:
        AutoCES implements Complex Exponential Smoothing (CES), a method that 
        generalizes standard exponential smoothing by using complex variables to 
        capture both level and seasonality information simultaneously. This approach 
        allows the model to effectively handle time series with complex or multiple 
        seasonal patterns without explicitly decomposing the series into separate 
        components. The "Auto" capability selects the optimal model structure based 
        on information criteria.

    Parameters
    ----------
    model_config : dict, optional
        Configuration parameters for the AutoCES model. Supported keys include:
        - model : str
            Model identifier, e.g., "autoces".
        - aliases : list of str
            Alternative names, e.g., ["auto-ces", "auto_ces"].
        - season_length : int
            The length of the seasonal cycle (periodicity).
        - n_windows : int
            Number of windows used for cross-validation or estimation.
        - levels : list of int or float
            Confidence levels for prediction intervals (e.g., [80, 95]).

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
    num_features : int, default=1
        Number of input features (channels) in each time series.
    device : str, optional
        Device identifier. Generally unused for CPU-bound statistical methods.

    References
    ----------
    .. [1] Svetunkov, I. (2012). 
       "Complex Exponential Smoothing." 
       In *Proceedings of the 32nd International Symposium on Forecasting*.
    .. [2] Svetunkov, I., Kourentzes, N., & Ord, K. (2022).
       "Complex Exponential Smoothing for Time Series Forecasting."
       *Naval Research Logistics (NRL)*.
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
                 num_features=1,
                 device=None):
        
        self.model_type = "autoces"
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.dataset_config = dataset_config.copy()
        self.model_config = model_config.copy()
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
