import pandas as pd
import numpy as np
import time
from joblib import Parallel, delayed
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
import pmdarima as pm
from torch.utils.data import DataLoader, TensorDataset
import torch

from ...data.data_utils import split_time
from ...models.ARCH import ARCH
from ...models.GARCH import GARCH
from ...models.BATS import BATS
from ...models.TBATS import TBATS
from ...models.NaiveModels import NaiveMean, NaiveSeasonal, NaiveDrift, NaiveMovingAverage
from ...models.Adida import ADIDA, ConformalIntervals
from ...models.AutoCES import AutoCES
from ...models.Croston import CrostonClassic as Croston
from ...models.IMAPA import IMAPA
from ...data.dataset import TimeSeriesDataset, StatisticalTimeSeriesDataset

from ..base import BaseForecaster

from ...utils.utils import long_to_wide, wide_to_long, detect_format
from ..base import register

@register("stats_base")
class StatisticalForecaster(BaseForecaster):
    """
    A unified forecaster for statistical time series models. 
    
    it includes:
    ['arima', 
    'autoarima', 
    'sarima', 
    'exponentialsmoothing', 
    'simpleexpsmoothing', 
    'theta', 
    'holtwinters',
    'arch',
    'garch',
    'autoregressive',
    'bats',
    'tbats',
    'naive_mean',
    'naive_seasonal',
    'naive_drift',
    'naive_moving_avg',
    'ets',
    'autoets',
    'adida',
    'autoces',
    'croston',
    'imapa']
    
    This class provides a structured approach to:
    1. Initialize a specific statistical model type
    2. Train it on historical data
    3. Generate forecasts on test data using rolling forecasting
       with model updates when new data becomes available
    """

    def __init__(self, 
                 model_type='arima',
                 model_config=None,
                 dataset_config=None,
                 inverse=False,
                 sampling="none",
                 sampling_rate=1.0,
                 verbose=True,
                 max_seq_len=2000,
                 min_seq_len=None, 
                 random_state=42,
                 seq_len=None,
                 pred_len=None,
                 label_len=None,
                 num_features=None,
                 device=None):
        
        self.model_type = model_type.lower()
        print(f"The model type: {self.model_type}")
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
        # Frequency for model updates (default: update after every prediction)
        self.seasonal_period = self._calculate_seaonal_period(self.freq)

        print("Seasonal period: ", self.seasonal_period)
        self.model_config["seasonal_period"] = self.seasonal_period
        self.max_seq_len = max_seq_len # maximum input length to avoid too long sequence
        if min_seq_len:
            self.min_seq_len = max(min_seq_len, self.pred_len)
        else:
            self.min_seq_len = self.pred_len

        
        self._initialize_model()    
    
        self.model = None
        self.model_fit = None
        self.scaler = None
        self.results = None
        # Store the historical data for updating
        self.historical_data = None

    def _calculate_seaonal_period(self, freq):

        freq = freq.upper()
        if freq == "H":
            seasonal_period = 24
        elif freq == "D":
            seasonal_period = 7
        elif freq in ["MS", "M"]:
            seasonal_period = 12
        elif freq in ["Q", "QS"]:
            seasonal_period = 4
        else:
            seasonal_period = 1

        return seasonal_period
    
    def _initialize_model(self):

        valid_models = ['arima', 
                        'autoarima', 
                        'sarima', 
                        'exponentialsmoothing', 
                        'simpleexpsmoothing', 
                        'theta', 
                        'holtwinters',
                        'arch',
                        'garch',
                        'autoregressive',
                        'bats',
                        'tbats',
                        'naive_mean',
                        'naive_seasonal',
                        'naive_drift',
                        'naive_moving_avg',
                        'ets',
                        'autoets',
                        'adida',
                        'autoces',
                        'croston',
                        'imapa']
        
        if self.model_type not in valid_models:
            raise ValueError(f"Unknown model type: {self.model_type}. Choose from {valid_models}")
        
        # Default model configurations
        if self.model_config is None:
            if self.model_type == 'arima':
                self.model_config = {
                    "order": (1, 1, 1)
                }
            elif self.model_type == 'autoarima':
                self.model_config = {
                    "start_p": 0, "start_q": 0,
                    "max_p": 5, "max_q": 5,
                    "d": None, "seasonal": False,
                    "information_criterion": "aic",
                    "trace": True if self.verbose else False,
                    "error_action": "ignore",
                    "stepwise": True
                }
            elif self.model_type == 'sarima':
                self.model_config = {
                    "order": (1, 1, 1),
                    "seasonal_order": (1, 1, 1, self.seasonal_period),
                    "enforce_stationarity": False,
                    "enforce_invertibility": False
                }
            elif self.model_type in ['exponentialsmoothing', 'holtwinters']:
                self.model_config = {
                    "trend": "add",
                    "seasonal": "add",
                    "seasonal_period": self.seasonal_period,
                    "damped_trend": False
                }
            elif self.model_type == 'simpleexpsmoothing':
                self.model_config = {
                    "smoothing_level": 0.6
                }
            elif self.model_type == 'theta':
                self.model_config = {
                    "period": 12
                }
            elif self.model_type in ['arch', 'garch', 'bats', 'tbats', 'naive_mean', 'naive_seasonal', 'naive_drift', 'naive_moving_avg']:
                self.model_config = {}
            elif self.model_type == 'autoregressive':
                self.model_config = {
                    "lags": 7, 
                    "trend": "c",
                    "seasonal": False,
                    "period": None
                }
            elif self.model_type == 'ets':
                self.model_config = {
                    "error": "add",
                    "seasonal": "add",
                    "seasonal_periods": self.seasonal_period,
                    "damped_trend": False, 
                    "initialization_method": 'estimated', 
                    "initial_level": None, 
                    "initial_trend": None, 
                    "initial_seasonal": None, 
                    "bounds": None, 
                    "dates": None, 
                    "freq": None, 
                    "missing": 'none'
                }
            elif self.model_type == 'autoets':
                self.model_config = {
                    "initialization_method": 'estimated', 
                    "initial_level": None, 
                    "initial_trend": None, 
                    "initial_seasonal": None, 
                    "bounds": None, 
                    "dates": None, 
                    "freq": None, 
                    "missing": 'none',
                    "n_jobs": 1,
                    "information_criterion": "aic"
                }
            elif self.model_type == 'adida' or self.model_type == 'croston' or self.model_type == 'imapa':
                self.model_config = {
                    "n_windows": 2,
                    "levels": [80, 95]
                }
            elif self.model_type == 'autoces':
                self.model_config = {
                    "season_length": 1,
                    "n_windows": 2,
                    "levels": [80, 95]
                }

        # Convert list to tuple for order parameters if needed
        if 'order' in self.model_config and isinstance(self.model_config['order'], list):
            self.model_config['order'] = tuple(self.model_config['order'])
        
        if 'seasonal_order' in self.model_config and isinstance(self.model_config['seasonal_order'], list):
            self.model_config['seasonal_order'] = tuple(self.model_config['seasonal_order'])
        
        
        # For seasonal models, ensure we have at least 2 seasonal cycles
        if self.model_type in ['exponentialsmoothing', 'holtwinters', 'sarima', 'ets', 'autoets']:

            self.min_seasonal_len = 2 * self.seasonal_period
            self.min_seq_len = max(self.min_seq_len, self.min_seasonal_len)

        if self.verbose:
            print(f"Model type: {self.model_type}")
            print(f"Horizon: {self.pred_len}")
            print(f"Model config: {self.model_config}")

    def _fit_model(self, train_series, train_timestamp=None):
        """Helper method to fit the statistical model on given data."""

        # fix issue with 2+ dimensions on univaraite
        if self.num_features == 1:
            train_series = np.asarray(train_series, dtype=np.float64).reshape(-1,)
        assert np.isfinite(train_series).all(), "NaN/Inf in series"
        
        if self.model_type == 'arima':
            model = ARIMA(train_series, 
                          order=self.model_config.get("order", [1,1,1]))
            model_fit = model.fit()
            
        elif self.model_type == 'autoarima':
            # For AutoARIMA, we can update the existing model if available
            if self.model_fit is not None and hasattr(self.model_fit, 'update'):
                model_fit = self.model_fit.update(train_series, maxiter=self.model_config.get("maxiter", 50))
                model = model_fit
            else:
                model_fit = pm.auto_arima(
                    train_series,
                    start_p=self.model_config.get("start_p", 0),
                    start_q=self.model_config.get("start_q", 0),
                    max_p=self.model_config.get("max_p", 5),
                    max_q=self.model_config.get("max_q", 5),
                    d=self.model_config.get("d", None),
                    seasonal=self.model_config.get("seasonal", False),
                    information_criterion=self.model_config.get("information_criterion", "aic"),
                    trace=self.model_config.get("trace", False),
                    error_action=self.model_config.get("error_action", "ignore"),
                    stepwise=self.model_config.get("stepwise", True),
                    max_iter=self.model_config.get("maxiter", 50),
                    random_state=self.random_state
                )
                model = model_fit
            
        elif self.model_type == 'sarima':
            
            if self.seasonal_period > 1:
                seasonal_order = (1,1,1,self.seasonal_period)
            else:
                seasonal_order = (0,0,0,0)
            model = SARIMAX(
                train_series,
                order=self.model_config.get("order", (1, 1, 1)),
                seasonal_order=seasonal_order,
                enforce_stationarity=self.model_config.get("enforce_stationarity", False),
                enforce_invertibility=self.model_config.get("enforce_invertibility", False)
            )
            model_fit = model.fit(disp=False)
            
        elif self.model_type == 'exponentialsmoothing' or self.model_type == 'holtwinters':

            if self.seasonal_period > 1:
                seasonal = "add"
                seasonal_period = self.seasonal_period
            else:
                seasonal = None
                seasonal_period = None
            model = ExponentialSmoothing(
                train_series,
                trend=self.model_config.get("trend", "add"),
                seasonal=seasonal,
                seasonal_periods=seasonal_period,
                damped_trend=self.model_config.get("damped_trend", False)
            )
            model_fit = model.fit()
            
        elif self.model_type == 'simpleexpsmoothing':
            model = SimpleExpSmoothing(train_series)
            model_fit = model.fit(
                smoothing_level=self.model_config.get("smoothing_level", 0.6)
            )
            
        elif self.model_type == 'theta':
            model = ThetaModel(
                train_series,
                period=self.model_config.get("period", 12)
            )
            model_fit = model.fit()
        elif self.model_type == 'arch':
            model = ARCH()
            model_fit = model.fit(train_series)
        elif self.model_type == 'garch':
            model = GARCH()
            model_fit = model.fit(train_series)
        elif self.model_type == 'autoregressive':

            model = AutoReg(
                train_series,
                lags=self.model_config.get("lags"), 
                trend=self.model_config.get("trend"), 
                seasonal=self.model_config.get("seasonal"), 
                period=self.model_config.get("period")
            )
            model_fit = model.fit()
        
        elif self.model_type == 'bats':
            model = BATS(n_jobs=1)  # no worker processes: they break scripts without a __main__ guard
            model_fit = model.fit(train_series)

        elif self.model_type == 'tbats':
            model = TBATS(n_jobs=1)  # no worker processes: they break scripts without a __main__ guard
            model_fit = model.fit(train_series)
        elif self.model_type == 'naive_mean':
            model = NaiveMean()
            model_fit = model.fit(train_series)
        elif self.model_type == 'naive_seasonal':
            model = NaiveSeasonal(K=self.model_config.get("K",12))
            model_fit = model.fit(train_series)
        elif self.model_type == 'naive_drift':
            model = NaiveDrift()
            model_fit = model.fit(train_series)
        elif self.model_type == 'naive_moving_avg':
            model = NaiveMovingAverage(input_chunk_length=self.model_config.get("input_chunk_length", 12))
            model_fit = model.fit(train_series)
        elif self.model_type == 'ets':
            if self.seasonal_period > 1:
                seasonal = "add"
                seasonal_period = self.seasonal_period
            else:
                seasonal = None
                seasonal_period = None
            model = ETSModel(
                endog=train_series,
                error=self.model_config["error"],
                trend=self.model_config["trend"],
                seasonal=seasonal,
                seasonal_periods=seasonal_period,
                damped_trend=self.model_config["damped_trend"],
                initialization_method=self.model_config["initialization_method"],
                initial_level=self.model_config["initial_level"],
                initial_trend=self.model_config["initial_trend"],
                initial_seasonal=self.model_config["initial_seasonal"],
                bounds=self.model_config["bounds"],
                dates=self.model_config["dates"],
                missing=self.model_config["missing"]
            )
            model_fit = model.fit(disp=False)
            
        elif self.model_type == 'adida':
            prediction_intervals = ConformalIntervals(n_windows=self.model_config["n_windows"])
            model = ADIDA(
                prediction_intervals=prediction_intervals
            )
            model_fit = model.fit(train_series)
        elif self.model_type == 'autoces':
            prediction_intervals = ConformalIntervals(n_windows=self.model_config["n_windows"])
            seasonal_length = self.model_config["season_length"]
            model = AutoCES(
                season_length=seasonal_length,
                prediction_intervals=prediction_intervals
            )
            model_fit = model.fit(train_series)
        elif self.model_type == 'croston':
            prediction_intervals = ConformalIntervals(n_windows=self.model_config["n_windows"])
            model = Croston(
                prediction_intervals=prediction_intervals
            )
            model_fit = model.fit(train_series)
        elif self.model_type == 'imapa':
            prediction_intervals = ConformalIntervals(n_windows=self.model_config["n_windows"])
            model = IMAPA(
                prediction_intervals=prediction_intervals
            )
            model_fit = model.fit(train_series)

        return model, model_fit
    
    def fit(self, data_df, val_ratio=0.25, norm=True):
        """Fit the model given the training data (pd.DataFrame)"""
        try:

            self.norm = norm
            print("Reading data for dataset: {}".format(self.dataset_config.get('dataset')))

            if detect_format(data_df) == "wide":
                data_df = wide_to_long(data_df) # transform to long table
                print("Transform wide table to long table.")
            
            # split and prepare the training and validation data
            # statistical model dont need to train seperately for validation
            train_data, train_val_data, val_split_time_index = split_time(data_df, ratio=val_ratio, seq_len=None)
            
            if len(train_val_data) < val_split_time_index + self.pred_len:

                print(f"val ratio: {val_ratio}, {train_val_data.shape}, {val_split_time_index}, {self.pred_len}")
                raise ValueError("Not enough data for training.")
            
            train_set = StatisticalTimeSeriesDataset(
                data_df=train_data,
                seq_length=self.seq_len,
                pred_length=self.pred_len,
                rolling_start_index=0,
                norm=self.norm
            )

            _, _, fcts_train, self.scaler = train_set.get_data()

            
            train_val_set = StatisticalTimeSeriesDataset(
                data_df=train_val_data,
                seq_length=self.seq_len,
                pred_length=self.pred_len,
                rolling_start_index=val_split_time_index,
                sampling=self.sampling,
                sampling_rate=self.sampling_rate,
                scaler=self.scaler,
                norm=self.norm
            )
            
            X_train_val, y_train_val, fcts_train_val, _ = train_val_set.get_data()
            
            if self.verbose:
                print(f"Train+Val data shape: {train_val_data.shape} | Number of input seq: {len(X_train_val)} | Prediction Label: {y_train_val.shape}")
            
            # Fit the appropriate statistical model
            self.model, self.model_fit = self._fit_model(np.array(X_train_val[-1], dtype=float).flatten(), fcts_train_val[-1])

            self.historical_data = train_val_set.data_scaled
            
            # # validation with rolling (#TODO implementation)
            # print("[Start Validation]")
   
            return self
            
        except Exception as e:
            print(f"Error during model fitting: {e}")
            import traceback
            traceback.print_exc()
            raise


    
    def _prepare_future_date(self, df_sid, pred_len):
        """Fetch the future date give dataframe from each sid."""

        date_sid = pd.to_datetime(df_sid['date'].drop_duplicates())

        last_date = date_sid.max()
        freq = pd.infer_freq(date_sid)

        if freq is None:
            raise ValueError("Cannot infer frequency from date_sid. Please provide one explicitly.")

        future_dates = pd.date_range(
            start=last_date + pd.tseries.frequencies.to_offset(freq),
            periods=pred_len,
            freq=freq
        ).to_list()

        return future_dates


    def predict(self, 
                context_df, 
                return_type="dataframe"
                ):
        """
        Generate predictions based on context data (historical data) using statistical models.
        Ensures consistent handling for all model types.
        """

        try:
            
            self._prepare_test_data(context_df)
            
            preds = []
            trues = []

            for i, (x_seq, y_true, x_timestamp) in enumerate(zip(self.X_test, self.y_test, self.fcts_test)):
                # Extract current sequence - using batch_size=1
                
                x_seq_len_new = min(len(x_seq), self.max_seq_len)
                x_seq = x_seq[-x_seq_len_new:]
                x_timestamp = x_timestamp[-x_seq_len_new:]

                if len(x_seq) < self.min_seq_len:

                    raise ValueError(f"Not enough input sequence data for training (at least minimum sequence length={self.min_seq_len})")

                x_seq = np.array(x_seq, dtype=float).flatten()
                
                # fit model
                self.model, self.model_fit = self._fit_model(x_seq, x_timestamp)
                
                # predict from fitted model
                y_pred = self._predict_model(x_seq, x_timestamp)
                
                # Store predictions and truths
                preds.append(y_pred)
                trues.append(y_true)

                if self.verbose:
                    print(f"Model input shape: {x_seq.shape}, model output shape: {y_true.shape}")

                
            # Stack all predictions and true values
            if preds:
                preds = np.stack(preds, axis=0)
                trues = np.stack(trues, axis=0)
            else:
                print("No predictions were generated")
                preds = np.array([])
                trues = np.array([])
            
            # the models are fitted on the raw context, so preds are already in the original scale

            # return array or dataframe
            return_type = return_type.lower()
            if return_type == "array":
                return preds.astype(float)
            
            elif return_type == "dataframe":

                # prepare prediction df based on previously generated future_df
                future_df_pred = self.future_df_all.copy()
                future_df_pred['data'] = preds.flatten()
                future_df_pred = long_to_wide(future_df_pred)

                return future_df_pred
            
            else:
                assert return_type in ["array", "dataframe"]

        except Exception as e:
            print(f"Error during prediction: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _predict_model(self, x_data, x_timestamp=None):
        
        # fix the internal issue with "detected shape was (2,) + inhomogeneous part" on univaraite
        if self.num_features == 1:
            x_data = x_data.reshape(-1, )
        # Make forecast using current model
        if self.model_type == 'autoarima':
            y_pred = self.model_fit.predict(n_periods=self.pred_len)
        elif self.model_type in ['arima', 'sarima']:
            y_pred = self.model_fit.forecast(steps=self.pred_len)
        elif self.model_type == 'arch' or self.model_type == 'garch':
            y_pred = self.model_fit.forecast(x_data, self.pred_len)
        elif self.model_type == 'autoregressive' or self.model_type == 'bats' or self.model_type == 'tbats':
            y_pred = self.model_fit.forecast(steps=self.pred_len)
        elif self.model_type == "naive_mean":
            y_pred = self.model_fit.predict(self.pred_len)
        elif self.model_type == "naive_seasonal":
            y_pred = self.model_fit.predict(self.pred_len)
        elif self.model_type == "naive_drift":
            y_pred = self.model_fit.predict(self.pred_len)
        elif self.model_type == "naive_moving_avg":
            y_pred = self.model_fit.predict(self.pred_len)
        elif self.model_type in ["kalman", "kalmanfilter", "kalman_filter"]:
            y_pred = self.model_fit.predict(self.pred_len)
        elif self.model_type == 'adida' or self.model_type == 'croston' or self.model_type == 'imapa':
            y_pred = self.model_fit.predict(h=self.pred_len, level=self.model_config["levels"])["mean"]
        elif self.model_type == 'autoces':
            y_pred = self.model_fit.predict(h=self.pred_len, level=self.model_config["levels"])["mean"]
        else:
            y_pred = self.model_fit.forecast(self.pred_len)
        # Convert to numpy array if needed
        if isinstance(y_pred, (pd.Series, pd.DataFrame)):
            y_pred = y_pred.values
        
        # To support MTS
        if len(x_data.shape) == 2:
            n_channel = x_data.shape[1]
        else:
            n_channel = 1

        # Reshape predictions to match expected shape [pred_len, n_channels]
        y_pred = np.array(y_pred).reshape(self.pred_len, n_channel)

        return y_pred


    def _prepare_test_data(self, data_df):

        """Prepare test data for inference (non_rolling)"""

        # Sanity Check
        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df) # transform to long table
            print("Transform wide table to long table.")

        # only support sinle series
        if len(ids) > 1:
            raise ValueError(f"Only single series (id) is supported. Found {len(ids)} ids.")
        
        # generate dummy future data, with horizon length
        df_sid = data_df.copy()

        # get the future date df (dummy)
        future_dates = self._prepare_future_date(df_sid, self.pred_len)

        col_order = sorted(df_sid["cols"].unique())  # same order as the pivoted data

        future_df_sid = pd.DataFrame({
                "id":   df_sid["id"].iloc[0],
                "date": np.repeat(future_dates, len(col_order)),
                "cols": np.tile(col_order, len(future_dates)),
                "data": np.nan,
            })
        
        self.future_df_all = future_df_sid.copy()

        # append and sort (id, date, cols) for data preprocessing
        df_sid_ext = (
                pd.concat([df_sid, future_df_sid], ignore_index=True)
                .sort_values(["id", "date", "cols"], kind="stable")
                .reset_index(drop=True)
            )

        rolling_start_index = len(data_df) # use all data as history data

        test_set = StatisticalTimeSeriesDataset(
            data_df=df_sid_ext,
            seq_length=self.seq_len,
            pred_length=self.pred_len,
            rolling_start_index=rolling_start_index,
            sampling="none", # using rollingstrategy below
            sampling_rate=1.0,
            scaler=self.scaler,
            norm=False
        )
        
        X_test, y_test, fcts_test, _ = test_set.get_data()

        assert len(X_test) == len(y_test) 
        assert len(y_test) == len(fcts_test)

        if len(X_test) > 1:
            raise ValueError(f"Only support single series prediction with non-rolling strategy. Found {len(X_test)} rolling windows")

        self.X_test, self.y_test, self.fcts_test = X_test, y_test, fcts_test

        if self.verbose:
            print(f"Generated test data: x_test: {self.X_test[0].shape} | y_test: {self.y_test[0].shape} | from extended dataframe: {df_sid_ext.shape}")

        return self

    def _prepare_test_data_rolling(self, data_df, rolling_start_index):

        test_set = StatisticalTimeSeriesDataset(
            data_df=data_df,
            seq_length=self.seq_len,
            pred_length=self.pred_len,
            rolling_start_index=rolling_start_index,
            sampling="none", # using rollingstrategy below
            sampling_rate=1.0,
            scaler=self.scaler,
            norm=self.rolling_norm
        )
        
        X_test, y_test, fcts_test, _ = test_set.get_data()

        # Apply rolling sampler for each series (if provided)
        if getattr(self, "rolling_strategy", None) is not None:
            X_test = self.rolling_strategy.sample(X_test)
            y_test = self.rolling_strategy.sample(y_test)
            fcts_test = self.rolling_strategy.sample(fcts_test)

        self.X_test, self.y_test, self.fcts_test = X_test, y_test, fcts_test

        return self


    def rolling_predict(self, 
                        data_df, 
                        rolling_strategy=None,
                        norm=None,
                        return_type="array", 
                        rolling_start_index=None
                        ):

        """
        Generate predictions on test data using statistical models with rolling approach.
        Ensures consistent handling for all model types.
        """
        
        # load rolling (sampling) strategy
        self.rolling_strategy = rolling_strategy
        self.rolling_norm = bool(norm)

        try:

            if detect_format(data_df) == "wide":
                data_df = wide_to_long(data_df) # transform to long table
                print("Transform wide table to long table.")
            
            if rolling_start_index is None:
            
                if hasattr(self, 'historical_data'):
                    rolling_start_index = len(self.historical_data)
                    print("Rolling start: ", len(self.historical_data))
                else:
                    rolling_start_index = data_df['date'].nunique() * 0.5

            self.rolling_start_index = rolling_start_index

            self._prepare_test_data_rolling(data_df, 
                                    self.rolling_start_index)
            
            if self.verbose:
                print(f"Rolling data shape: X_test: ({len(self.X_test)}, ...), y_test: {self.y_test.shape}")
                print(f"Sequence length from {len(self.X_test[0])} to {len(self.X_test[-1])}")
                print(f"All Data length: {data_df['date'].nunique()} | Roling start: {rolling_start_index} | Horizon: {self.pred_len}")
            
            preds = []
            trues = []

            for i, (x_seq, y_true, x_timestamp) in enumerate(zip(self.X_test, self.y_test, self.fcts_test)):
                # Extract current sequence - using batch_size=1
                
                # check input sequence
                x_seq_len_new = min(len(x_seq), self.max_seq_len)
                x_seq = x_seq[-x_seq_len_new:]
                x_seq = np.array(x_seq, dtype=float)
                x_timestamp = x_timestamp[-x_seq_len_new:]

                input_ts_len, n_channel = x_seq.shape

                if len(x_seq) < self.min_seq_len:
                    raise ValueError(f"Not enough input sequence data for training (at least minimum sequence length={self.min_seq_len})")


                if self.verbose:
                    print(f"Rolling Iter {i} | Model input shape: {x_seq.shape}, model output shape: {y_true.shape}")
                    # print(f"x: {x_seq[-5:]} | y: {y_true[:5]}")

                # fit model
                self.model, self.model_fit = self._fit_model(x_seq, x_timestamp)
                
                # predict from fitted model
                y_pred = self._predict_model(x_seq, x_timestamp)
                
                # Store predictions and truths
                preds.append(y_pred)
                trues.append(y_true)

                
            # Stack all predictions and true values
            if preds:
                preds = np.stack(preds, axis=0)
                trues = np.stack(trues, axis=0)
            else:
                print("No predictions were generated")
                preds = np.array([])
                trues = np.array([])

            # Inverse transform if needed
            if self.scaler and self.inverse and self.rolling_norm and preds.size > 0:
                shape = preds.shape
                preds = self.scaler.inverse_transform(preds.reshape(-1, shape[-1])).reshape(shape)
                trues = self.scaler.inverse_transform(trues.reshape(-1, shape[-1])).reshape(shape)

            if self.verbose and preds.size > 0:
                print(f"Predictions shape: {preds.shape}, True values shape: {trues.shape}")
            
            if return_type == "array":
                return preds.astype(np.float32), trues.astype(np.float32)
            
            elif return_type == "dataframe":

                N, H, C = preds.shape
                if getattr(self, "feat_col_name", None) is None:
                    self.feat_col_name = data_df['cols'].unique()

                self.window_ids_test = data_df['id'].unique().tolist() * N # assume single series id

                P = np.transpose(preds, (0, 2, 1))  # (N, C, H) float32
                T = np.transpose(trues, (0, 2, 1))  # (N, C, H) float32

                fcts_test_list = [self.fcts_test[i][-1] for i in range(len(self.fcts_test))]

                pred_data = {"id": self.window_ids_test, "fct": pd.to_datetime(fcts_test_list)}
                true_data = {"id": self.window_ids_test, "fct": pd.to_datetime(fcts_test_list)}

                for j, name in enumerate(self.feat_col_name):
                    pred_data[name] = [P[i, j, :].astype(np.float32).tolist() for i in range(N)]
                    true_data[name] = [T[i, j, :].astype(np.float32).tolist() for i in range(N)]

                pred_df = pd.DataFrame(pred_data)
                true_df = pd.DataFrame(true_data)

                return pred_df, true_df

            
        except Exception as e:
            print(f"Error during prediction: {e}")
            import traceback
            traceback.print_exc()
            raise

