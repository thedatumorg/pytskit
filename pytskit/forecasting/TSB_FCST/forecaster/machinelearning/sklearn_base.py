import pandas as pd
import numpy as np
import time
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, AdaBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb
import torch

from ...data.data_utils import split_time
from ...data.dataset import TimeSeriesDataset

from ...utils.utils import long_to_wide, wide_to_long, detect_format

from ..base import BaseForecaster
from ..base import register

@register("ml_base")
class SklearnForecaster(BaseForecaster):
    """
    A unified forecaster for scikit-learn regression models for time series forecasting.
    
    This class provides a structured approach to:
    1. Initialize a specific sklearn model type
    2. Train it on historical data
    3. Generate forecasts on test data using rolling forecasting
       with model updates when new data becomes available
    
    Supported models:
    - DecisionTree
    - LinearRegression
    - Ridge
    - Lasso
    - ElasticNet
    - KNeighbors
    - SVR
    - RandomForest
    - GradientBoosting
    - Huber
    - ExtraTrees
    - AdaBoost
    - XGBoost
    """

    def __init__(self, 
                 model_type='RandomForest',
                 model_config=None,
                 dataset_config=None,
                 inverse=False,
                 num_features=None,
                 sampling="none",
                 sampling_rate=1.0,
                 use_direct_forecast=True,
                 verbose=True,
                 random_state=42):
        
        self.model_type = model_type
        self.seq_len = dataset_config.get('sequence_length', 16)
        self.pred_len = dataset_config.get('horizon', 16)
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.dataset_config = dataset_config
        self.use_direct_forecast = use_direct_forecast

        self.num_features = num_features
        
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
    
    def _initialize_model(self):
        """Initialize the selected sklearn model"""
        base_estimators = {
            "DecisionTree": DecisionTreeRegressor(random_state=self.random_state),
            "LinearRegression": LinearRegression(),
            "LightGBM": lgb.LGBMRegressor(
                n_estimators=self.model_config.get("n_estimators", 100),
                learning_rate=self.model_config.get("learning_rate", 0.1),
                max_depth=self.model_config.get("max_depth", 5),
                num_leaves=self.model_config.get("num_leaves", 40),
                random_state=self.random_state
            ),
            "Ridge": Ridge(alpha=self.model_config.get("ridge_alpha", 1.0)),
            "Lasso": Lasso(alpha=self.model_config.get("lasso_alpha", 1.0)),
            "ElasticNet": ElasticNet(
                alpha=self.model_config.get("elastic_alpha", 1.0), 
                l1_ratio=self.model_config.get("elastic_l1", 0.5),
                random_state=self.random_state
            ),
            "KNeighbors": KNeighborsRegressor(
                n_neighbors=self.model_config.get("n_neighbors", 5)
            ),
            "SVR": SVR(
                kernel='rbf', 
                C=self.model_config.get("C", 1.0), 
                epsilon=self.model_config.get("epsilon", 0.1)
            ),
            "RandomForest": RandomForestRegressor(
                n_estimators=self.model_config.get("random_forest_n_estimators", 100), 
                max_depth=self.model_config.get("random_forest_max_depth"),
                random_state=self.random_state
            ),
            "GradientBoosting": GradientBoostingRegressor(
                n_estimators=self.model_config.get("gradient_boost_n_estimators", 100), 
                learning_rate=self.model_config.get("learning_rate", 0.1),
                random_state=self.random_state
            ),
            "Huber": HuberRegressor(),
            "ExtraTrees": ExtraTreesRegressor(
                n_estimators=self.model_config.get("extra_trees_n_estimators", 100),
                random_state=self.random_state
            ),
            "AdaBoost": AdaBoostRegressor(
                n_estimators=self.model_config.get("adaboost_n_estimators", 50),
                learning_rate=self.model_config.get("adaboost_learning_rate", 1.0),
                random_state=self.random_state
            ),
            "XGBoost": xgb.XGBRegressor(
                n_estimators=self.model_config.get("xgb_n_estimators", 100),
                max_depth=self.model_config.get("xgb_max_depth", 6),
                learning_rate=self.model_config.get("xgb_learning_rate", 0.1),
                subsample=self.model_config.get("xgb_subsample", 0.8),
                colsample_bytree=self.model_config.get("xgb_colsample_bytree", 0.8),
                objective=self.model_config.get("xgb_objective", 'reg:squarederror'),
                random_state=self.random_state
            )
        }
        
        if self.model_type not in base_estimators:
            raise ValueError(f"Unknown model type: {self.model_type}. Choose from {list(base_estimators.keys())}")
        
        base_model = base_estimators[self.model_type]
        
        self.batch_size = 1

        # For direct multi-step forecasting, wrap the model with MultiOutputRegressor
        if self.use_direct_forecast:
            return MultiOutputRegressor(base_model)
        else:
            return base_model
    
    def _prepare_features(self, X, is_training=False):
        """
        Prepare features for sklearn models.
        For time series, we need to flatten the input sequences.
        """
        # Reshape X from [batch_size, seq_len] or [batch_size, seq_len, features]
        # to [batch_size, seq_len*features]

        if len(X.shape) == 3:
            # Multivariate case
            batch_size, seq_len, n_features = X.shape
            X_reshaped = X.reshape(batch_size, seq_len * n_features)
        else:
            # Univariate case
            batch_size, seq_len = X.shape
            n_features = 1
            X_reshaped = X.reshape(batch_size, seq_len)
        
        # The dataset class has already applied the normalization
        if self.norm and is_training:
            # Create feature names for potential feature importance analysis
            self.feature_names = []
            for t in range(seq_len):
                for f in range(n_features):
                    self.feature_names.append(f"t-{seq_len-t}_feature-{f}")
        
        return X_reshaped.copy()
    
    def _prepare_targets(self, y):
        """
        Prepare target values for sklearn models.
        For direct forecasting, we need to reshape the targets.
        """
        if len(y.shape) == 3:
            # Target has shape [batch_size, pred_len, features]
            batch_size, pred_len, n_features = y.shape
            if self.use_direct_forecast:
                # For direct forecasting, reshape to [batch_size, pred_len*features]
                y_reshaped = y.reshape(batch_size, pred_len * n_features)
            else:
                # For recursive forecasting, we only need the first step
                y_reshaped = y[:, 0, :].reshape(batch_size, n_features)
        else:
            # Target has shape [batch_size, pred_len]
            batch_size, pred_len = y.shape
            if self.use_direct_forecast:
                # For direct forecasting, keep as is
                y_reshaped = y
            else:
                # For recursive forecasting, we only need the first step
                y_reshaped = y[:, 0].reshape(-1, 1)
                
        return y_reshaped
    

    def _prepare_train_val_data(self, data_df, val_ratio=0.25):


        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df)
            print("Transform wide table to long table.")


        X_list_train, y_list_train,  fcts_list_train = [], [], []
        X_list_val, y_list_val, fcts_list_val = [], [], []
        self.scalers = {}


        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

            train_df, val_df = split_time(df_sid, 
                                          ratio=val_ratio, 
                                          seq_len=self.seq_len)
            
            if len(train_df) < self.seq_len + self.pred_len:
                raise ValueError("Not enough data for training.")
            if len(val_df) < self.seq_len + self.pred_len: 
                raise ValueError("Not enough data for validation.")
            
            train_set = TimeSeriesDataset(data_df=train_df,
                                          seq_length=self.seq_len,
                                          pred_length=self.pred_len,
                                          norm=self.norm
                                          )
        
            X_train, y_train, fcts_train, scaler = train_set.get_data()

            self.scaler = scaler # last series only, see self.scalers for all series
            self.scalers[sid] = scaler

            # Prepare features and targets for sklearn models
            X_train_prepared = self._prepare_features(X_train, is_training=True)
            y_train_prepared = self._prepare_targets(y_train)

            X_list_train.append(X_train_prepared)
            y_list_train.append(y_train_prepared)
            fcts_list_train.append(fcts_train)

            val_set = TimeSeriesDataset(data_df=val_df,
                                        seq_length=self.seq_len,
                                        pred_length=self.pred_len,
                                        scaler=scaler,
                                        norm=self.norm
                                        )
        
        
        
            X_val, y_val, fcts_val,  _ = val_set.get_data()

            # Prepare features and targets for sklearn models
            X_val_prepared = self._prepare_features(X_val, is_training=False)
            y_val_prepared = self._prepare_targets(y_val)

            X_list_val.append(X_val_prepared)
            y_list_val.append(y_val_prepared)
            fcts_list_val.append(fcts_val)

        # concatenate across sid
        self.X_train = np.concatenate(X_list_train, axis=0)
        self.y_train = np.concatenate(y_list_train, axis=0)
        self.fcts_train = np.concatenate(fcts_list_train, axis=0)

        self.X_val = np.concatenate(X_list_val, axis=0)
        self.y_val = np.concatenate(y_list_val, axis=0)
        self.fcts_val = np.concatenate(fcts_list_val, axis=0)
        
        
        train_dataset = TensorDataset(torch.tensor(self.X_train).float(), 
                                      torch.tensor(self.y_train).float()
                                      )
        val_dataset = TensorDataset(torch.tensor(self.X_val).float(), 
                                    torch.tensor(self.y_val).float()
                                    )
        
        train_loader = DataLoader(train_dataset, 
                                  batch_size=self.batch_size, 
                                  shuffle=True,
                                  drop_last=False)
        val_loader = DataLoader(val_dataset, 
                                batch_size=self.batch_size, 
                                shuffle=False,
                                drop_last=False)
        
        if self.verbose:
            print(f"Prepared -{sid}- training data shape: {X_train_prepared.shape}, {y_train_prepared.shape}")
            print(f"Prepared -{sid}- val data shape: {X_val_prepared.shape}, {y_val_prepared.shape}")

        return train_loader, val_loader

    def fit(self, data_df, val_ratio=0.25, norm=False):
        """Fit the model given the training data (pd.DataFrame)"""
        try:
            
            self.norm = norm
            
            self._prepare_train_val_data(data_df, val_ratio)
            
            
            # Fit the model
            start_time = time.time()

            self.model.fit(self.X_train, self.y_train)
            training_time = time.time() - start_time
            
            if self.verbose:
                print(f"Training completed in {training_time:.2f} seconds")
            
            val_pred = self.model.predict(self.X_val)
            training_time = time.time() - start_time
            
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

    def _prepare_test_data(self, data_df: pd.DataFrame):
        """
        Prepare test data for multi-series long-format input (no rolling):
        expects columns [id, date, cols, data] (id optional; if missing, treated as single-series).

        Builds sliding windows per id, concatenates across ids,
        and returns a DataLoader. Also stores per-window metadata:
        - self.fcts_test        : np.ndarray shape (N_total,)
        - self.window_ids_test  : list[str] or np.ndarray of ids per window (len N_total)
        """
        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df)
            print("Transform wide table to long table.")

        X_list, y_list, fcts_list, win_ids = [], [], [], []
        future_dfs = []
        
        self._test_scalers = {}

        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

            # get the future date df (dummy)
            future_dates = self._prepare_future_date(df_sid, self.pred_len)

            col_order = sorted(df_sid["cols"].unique())  # same order as the pivoted data

            future_df_sid = pd.DataFrame({
                "id":   df_sid["id"].iloc[0],
                "date": np.repeat(future_dates, len(col_order)),
                "cols": np.tile(col_order, len(future_dates)),
                "data": np.nan,
            })
            future_dfs.append(future_df_sid)

            # append and sort (id, date, cols)
            df_sid_ext = (
                pd.concat([df_sid, future_df_sid], ignore_index=True)
                .sort_values(["id", "date", "cols"], kind="stable")
                .reset_index(drop=True)
            )

            # generate sequence (sliding window w/ stride=1)
            test_set = TimeSeriesDataset(
                data_df=df_sid_ext,
                seq_length=self.seq_len,
                pred_length=self.pred_len,
                scaler=self._series_scaler(sid),
                sampling="none",                 
                sampling_rate=1.0,
                norm=getattr(self, "norm", False),
                random_state=self.random_state,
            )
            X_i, y_i, fcts_i, scaler_i = test_set.get_data()  # fcts_i aligns 1:1 with windows for this id
            self._test_scalers[sid] = scaler_i
            self.feat_col_name = test_set.get_feature_col_name()

            if X_i is None or len(X_i) == 0:
                raise ValueError(f"Test data sequences are not generated properly given id={sid}.")
            
            if len(X_i[-1]) < self.seq_len:
                raise ValueError(f"Test data sequences are not long enough ({len(X_i[-1])}) compared with seq_len={self.seq_len}.")
            
            # Prepare features and targets for sklearn models
            X_i_prepared = self._prepare_features(X_i, is_training=False)
            y_i_prepared = self._prepare_targets(y_i)

            # non-rolling, fetch the last window
            X_list.append([X_i_prepared[-1]])
            y_list.append([y_i_prepared[-1]])
            fcts_list.append([fcts_i[-1]])
            win_ids.extend([sid])

            
        if not X_list:
            raise ValueError("No test windows could be created from the provided dataframe.")

        # Concatenate across ids
        self.X_test = np.concatenate(X_list, axis=0)
        self.y_test = np.concatenate(y_list, axis=0)
        self.fcts_test = np.array(fcts_list)
        self.window_ids_test = np.array(win_ids)
        
        # concatenate all future dfs
        self.future_df_all = pd.concat(future_dfs, ignore_index=True)

        # Torch dataset/loader
        test_dataset = TensorDataset(
            torch.tensor(self.X_test).float(),
            torch.tensor(self.y_test).float(),
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
        )
        self.test_loader = test_loader

        return test_loader

    def _prepare_test_data_rolling(self, data_df: pd.DataFrame):
        """
        Prepare test data for multi-series long-format input:
        expects columns [id, date, cols, data] (id optional; if missing, treated as single-series).

        Builds sliding windows per id, concatenates across ids, applies optional rolling sampler,
        and returns a DataLoader. Also stores per-window metadata:
        - self.fcts_test        : np.ndarray shape (N_total,)
        - self.window_ids_test  : list[str] or np.ndarray of ids per window (len N_total)
        """

        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df)
            print("Transform wide table to long table.")


        X_list, y_list, fcts_list, win_ids = [], [], [], []

        self._test_scalers = {}

        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

            # generate sequence (sliding window w/ stride=1)
            test_set = TimeSeriesDataset(
                data_df=df_sid,
                seq_length=self.seq_len,
                pred_length=self.pred_len,
                scaler=self._series_scaler(sid),
                sampling="none",                     # sampling is handled by rolling_strategy below
                sampling_rate=1.0,
                norm=self.rolling_norm,
                random_state=self.random_state,
            )
            X_i, y_i, fcts_i, scaler_i = test_set.get_data()  # fcts_i aligns 1:1 with windows for this id
            self._test_scalers[sid] = scaler_i
            self.feat_col_name = test_set.get_feature_col_name()

            # Prepare features and targets for sklearn models
            X_i_prepared = self._prepare_features(X_i, is_training=False)
            y_i_prepared = self._prepare_targets(y_i)

            if X_i is None or len(X_i) == 0:
                raise ValueError(f"Test data sequences are not generated properly given id={sid}.")
            
            # Apply rolling sampler for each series (if provided)
            if getattr(self, "rolling_strategy", None) is not None:
                X_i_prepared = self.rolling_strategy.sample(X_i_prepared)
                y_i_prepared = self.rolling_strategy.sample(y_i_prepared)
                fcts_i = self.rolling_strategy.sample(fcts_i)

            X_list.append(X_i_prepared)
            y_list.append(y_i_prepared)
            fcts_list.append(fcts_i)
            win_ids.extend([sid] * len(X_i_prepared))

        if not X_list:
            raise ValueError("No test windows could be created from the provided dataframe.")

        # Concatenate across ids
        self.X_test = np.concatenate(X_list, axis=0)
        self.y_test = np.concatenate(y_list, axis=0)
        self.fcts_test = np.concatenate(fcts_list, axis=0)
        self.window_ids_test = np.array(win_ids)

        # Torch dataset/loader
        test_dataset = TensorDataset(
            torch.tensor(self.X_test).float(),
            torch.tensor(self.y_test).float()
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
        )

        if self.verbose:
            print(f"Test data shape: X_test: {self.X_test.shape}, y_test: {self.y_test.shape}")

        self.test_loader = test_loader

        return test_loader


    def _inference(self, 
                   rolling=True,
                   return_type="dataframe"):
        """Inference based on pre-generated test dataloader"""

        preds = []
        trues = []
        
        for i, (batch_x, batch_y) in enumerate(self.test_loader):
            x_seq = batch_x.numpy()
            y_true = batch_y.numpy()
            
            # Make the prediction for all steps at once
            
            y_pred = self.model.predict(x_seq)
            
            # Reshape prediction to match expected output format
            if len(y_pred.shape) == 2:  # [pred_len, features]
                N, M = y_true.shape
                y_pred = y_pred.reshape(N, self.pred_len, -1)
            if len(y_true.shape) == 2:  # [pred_len, features]
                y_true = y_true.reshape(N, self.pred_len, -1)
            
            assert len(y_true.shape) == 3
            
            # Store predictions
            preds.append(y_pred)  # Remove batch dimension
            trues.append(y_true)
        
        # Stack all predictions and true values
        if preds:
            preds = np.concatenate(preds, axis=0)
            trues = np.concatenate(trues, axis=0)

            # Ensure both have the same dimensions
            if len(preds.shape) != len(trues.shape):
                if len(preds.shape) > len(trues.shape):
                    # Add dimension to trues if needed
                    trues = trues.reshape(*trues.shape, 1)
                elif len(trues.shape) > len(preds.shape):
                    # Add dimension to preds if needed
                    preds = preds.reshape(*preds.shape, 1)
        else:
            print("No predictions were generated")
            preds = np.array([])
            trues = np.array([])
        
        # predict() always returns the original scale, rolling_predict() only if inverse=True
        if preds.size > 0 and (not rolling or (self.inverse and self.rolling_norm)):
            preds = self._inverse_scale(preds, self.window_ids_test)
            trues = self._inverse_scale(trues, self.window_ids_test)

        if len(preds.shape) == 2:
            preds = preds.unsqueeze(-1)
            trues = trues.unsqueeze(-1)
        
        if self.verbose and preds.size > 0:
            print(f"Predictions shape: {preds.shape}, True values shape: {trues.shape}")
        
        if return_type == "array":

            if rolling:
                return preds, trues
            else:
                return preds
        
        elif return_type == "dataframe":

            if rolling:
                return self._generate_dataframe_rolling_output(preds, trues)
            else:
                return self._generate_dataframe_output(preds, self.future_df_all)

        else:
            assert return_type in ["array", "dataframe"]

    def _generate_dataframe_output(self, preds, future_df_all):

        future_df_pred = self.future_df_all.copy()
        future_df_pred['data'] = preds.flatten()
        future_df_pred = long_to_wide(future_df_pred)

        return future_df_pred
    
    def _generate_dataframe_rolling_output(self, preds, trues):

        N, H, C = preds.shape
        if getattr(self, "feat_col_name", None) is None:
            self.feat_col_name = [f"f{c}" for c in range(C)]

        P = np.transpose(preds, (0, 2, 1))  # (N, C, H) float32
        T = np.transpose(trues, (0, 2, 1))  # (N, C, H) float32

        pred_data = {"id": self.window_ids_test, "fct": pd.to_datetime(self.fcts_test)}
        true_data = {"id": self.window_ids_test, "fct": pd.to_datetime(self.fcts_test)}

        for j, name in enumerate(self.feat_col_name):
            pred_data[name] = [P[i, j, :].astype(np.float32).tolist() for i in range(N)]
            true_data[name] = [T[i, j, :].astype(np.float32).tolist() for i in range(N)]

        pred_df = pd.DataFrame(pred_data)
        true_df = pd.DataFrame(true_data)

        return pred_df, true_df

    def predict(self, context_df, return_type="dataframe"):

        try:

            self._prepare_test_data(context_df)
            
            return self._inference(rolling=False,return_type=return_type)

            
        except Exception as e:
            print(f"Error during prediction: {e}")
            import traceback
            traceback.print_exc()
            raise

    
    def rolling_predict(self, data_df, 
                        rolling_strategy=None,
                        return_type="array", 
                        norm=None):
        """
        Generate predictions on test data.
        
        Parameters:
        -----------
        data_df : DataFrame
            Test data for prediction
        return_type : str, default="array"
            Format of the returned predictions
        """
        try:
            self.rolling_strategy = rolling_strategy
            self.rolling_norm = self._resolve_rolling_norm(norm)

            self._prepare_test_data_rolling(data_df)

            return self._inference(return_type=return_type)

            
        except Exception as e:
            print(f"Error during prediction: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def get_feature_importance(self):
        """
        Get feature importance for models that support it.
        Returns a list of (feature_name, importance) tuples.
        """
        if hasattr(self.model, 'estimators_') and hasattr(self.model.estimators_[0], 'feature_importances_'):
            # For MultiOutputRegressor with feature importance
            try:
                # Average feature importance across all estimators
                importances = np.mean([est.feature_importances_ for est in self.model.estimators_], axis=0)
                
                if self.feature_names is not None:
                    result = list(zip(self.feature_names, importances))
                    # Sort by importance
                    return sorted(result, key=lambda x: x[1], reverse=True)
                else:
                    return importances
            except:
                return None
        elif hasattr(self.model, 'feature_importances_'):
            # For single models with feature importance
            importances = self.model.feature_importances_
            
            if self.feature_names is not None:
                result = list(zip(self.feature_names, importances))
                # Sort by importance
                return sorted(result, key=lambda x: x[1], reverse=True)
            else:
                return importances
        elif hasattr(self.model, 'coef_'):
            # For linear models
            coefs = self.model.coef_
            
            if self.feature_names is not None:
                if len(coefs.shape) > 1:
                    # For multi-output models, take the average coefficient
                    avg_coefs = np.mean(np.abs(coefs), axis=0)
                    result = list(zip(self.feature_names, avg_coefs))
                else:
                    result = list(zip(self.feature_names, np.abs(coefs)))
                # Sort by importance
                return sorted(result, key=lambda x: x[1], reverse=True)
            else:
                return np.abs(coefs)
        else:
            return None
    
    def update_model_with_new_data(self, X_new, y_new):
        """
        Explicitly update the model with new observations.
        This can be called separately if not using automatic updates during prediction.
        
        Parameters:
        -----------
        X_new : array-like
            New input features
        y_new : array-like
            New target values
        """
        # Prepare the new data
        X_prepared = self._prepare_features(X_new, is_training=False)
        y_prepared = self._prepare_targets(y_new, for_training=True)
        
        # Update historical data
        if self.historical_X is None:
            self.historical_X = X_prepared
            self.historical_y = y_prepared
        else:
            self.historical_X = np.vstack((self.historical_X, X_prepared))
            self.historical_y = np.vstack((self.historical_y, y_prepared))
        
        # Retrain the model
        self.model.fit(self.historical_X, self.historical_y)
        
        if self.verbose:
            print(f"Model updated with {len(X_prepared)} new observations. Total historical data: {len(self.historical_X)}")
        
        return self