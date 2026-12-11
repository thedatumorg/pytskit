import lightgbm as lgb
from sklearn.preprocessing import StandardScaler

from .sklearn_base import SklearnForecaster
from ..base import register

@register("lightgbm")
class LightGBMRegressionTreeForecaster(SklearnForecaster):
    """
    LightGBM — Light Gradient Boosting Machine.

    Overview:
        LightGBM is a gradient boosting framework that uses tree-based learning algorithms. 
        It is designed to be distributed and efficient, with advantages such as faster 
        training speed, lower memory usage, and better accuracy. Unlike most decision 
        tree algorithms that grow trees level-wise, LightGBM grows trees leaf-wise 
        (best-first), choosing the leaf with max delta loss to grow, which tends to 
        reduce loss more than level-wise algorithms.

    Parameters
    ----------
    model_config : dict, optional
        Configuration parameters for the LightGBM model. Supported keys include:
        - model : str
            Model identifier, e.g., "LightGBM".
        - n_estimators : int, default=100
            Number of boosting iterations.
        - max_depth : int, default=5
            Maximum tree depth for base learners.
        - learning_rate : float, default=0.1
            Boosting learning rate.
        - num_leaves : int, default=40
            Maximum tree leaves for base learners.
        - lag : int, default=10
            The number of lag observations to use as input features (if applicable 
            to the specific data preparation strategy).

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
        - frequency : str 
    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default='none'
        Sampling strategy used during training dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples to select when a sampling strategy is used.
    use_direct_forecast : bool, default=True
        Whether to use a direct forecasting strategy (predicting all steps at once)
        or a recursive strategy.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.
    seq_len : int, optional
        Length of the input sequence.
    label_len : int, optional
        Length of the label sequence (included for interface compatibility).
    pred_len : int, optional
        Forecast horizon.
    num_features : int, optional
        Number of input features (channels). Currently only supports univariate (1).
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu").

    References
    ----------
    .. [1] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., ... & Liu, T. Y. (2017). 
       "Lightgbm: A highly efficient gradient boosting decision tree." 
       Advances in neural information processing systems, 30, 3146-3154.
    """

    def __init__(self,
                 model_config=None,
                 dataset_config=None,
                 inverse=False,
                 sampling="none",
                 sampling_rate=1.0,
                 use_direct_forecast=True,
                 verbose=True,
                 random_state=42,
                 seq_len=None,
                 label_len=None,
                 pred_len=None,
                 num_features=None,
                 device=None
                 ):
        
        self.model_type = "LightGBM"
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.dataset_config = dataset_config
        self.num_features = num_features
        self.device = device

        if self.num_features > 1:
            raise ValueError(f"Currently only support univariate forecasting. Found {self.num_features} feature or channels.")
        
        self.use_direct_forecast = use_direct_forecast
        
        self.freq = self.dataset_config.setdefault("frequency", 't')

        # Default model configurations
        if model_config is None:
            self.model_config = {
                "ridge_alpha": 1.0,
                "lasso_alpha": 1.0,
                "elastic_alpha": 1.0,
                "elastic_l1": 0.5,
                "n_neighbors": 5,
                "C": 1.0,
                "epsilon": 0.1,
                "random_forest_n_estimators": 100,
                "random_forest_max_depth": None,
                "gradient_boost_n_estimators": 100,
                "learning_rate": 0.1,
                "extra_trees_n_estimators": 100,
                "adaboost_n_estimators": 50,
                "adaboost_learning_rate": 1.0,
                "xgb_n_estimators": 100,
                "xgb_max_depth": 6,
                "xgb_learning_rate": 0.1,
                "xgb_subsample": 0.8,
                "xgb_colsample_bytree": 0.8,
                "xgb_objective": 'reg:squarederror',
            }
        else:
            self.model_config = model_config
        
        if self.verbose:
            print(f"Model type: {self.model_type}")
            print(f"Sequence length: {self.seq_len}, Horizon: {self.pred_len}")
            print(f"Direct forecasting: {self.use_direct_forecast}")
        
        self.scaler = None
        self.results = None
        self.historical_data = None
        self.X_scaler = StandardScaler()
        self.feature_names = None
        
        # Initialize model
        self.model = self._initialize_model()
    
