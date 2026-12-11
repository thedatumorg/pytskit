import torch
import torch.nn as nn
import torch.optim as optim
import time
import copy
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

from types import SimpleNamespace
from torch.utils.data import DataLoader, TensorDataset

from ...data.data_utils import split_time
from ...data.dataset import DeepLearningTimeSeriesDataset

from ...utils.utils import long_to_wide, wide_to_long, detect_format
from .deeplearning_base import DeepLearningForecaster

from ..base import register

@register("cyclenet", "cycle_net")
class CycleNetForecaster(DeepLearningForecaster):
    """
    CycleNet — Neural forecasting model designed to capture periodic and cyclic patterns.

    Overview:
    CycleNet models periodic structures in time series by learning cycle-aware 
    representations that enhance long-term forecasting. Its lightweight design 
    supports multiple backbone types and can optionally incorporate normalization 
    to stabilize training.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Placeholder for compatibility; not explicitly used by CycleNet.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects 
        "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the CycleNet model. Supported keys include:
        - model : str  
            Model name identifier, e.g., "cyclenet".
        - model_type : str  
            Backbone type (e.g., "mlp").
        - d_model : int  
            Hidden dimension of the network.
        - use_revin : bool  
            Whether to apply RevIN normalization.
        - batch_size : int  
            Training batch size.
        - num_epochs : int  
            Number of training epochs.
        - learning_rate : float  
            Learning rate for optimization.

        See ``pytskit/forecasting/TSB_FCST/configs/model_config.json``  
        for an example configuration.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
            Dataset name or identifier.
        - frequency : str  
            Sampling frequency (e.g., "Y", "M", "D", "H").
    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default='none'
        Sampling strategy used during training dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples to select when a sampling strategy is used.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Lin, S., Lin, W., Hu, X., Wu, W., Mo, R., & Zhong, H. (2024). 
           "CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns." 
           Thirty-eighth Conference on Neural Information Processing Systems (NeurIPS).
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
                "model": "cycleitransformer",
                "wrapper_function_name": "run_cycle_base",
                "model_type": "mlp", 
                "d_model": 512,
                "use_revin": True,
                "batch_size": 16,
                "num_epochs": 30,
                "learning_rate": 0.0001
            }
        else:
            self.model_config = model_config

        self.dataset_config = dataset_config


        # calculate cycle based on frequency
        self.freq = self.dataset_config.setdefault("frequency", 't')
        self.cycle = self._calculate_seaonal_period(self.freq)
        print("Found seasonal period (cycle): ", self.cycle)

        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            print(f"Using device: {self.device}")

        self.model = self._initialize_model()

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
        """Create and initialize the model instance."""

        from ...models.CycleNet import Model

        configs = SimpleNamespace(
  
            seq_len=self.seq_len,
            label_len=self.seq_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            use_revin=self.model_config.setdefault("use_revin", True),
            model_type=self.model_config.setdefault("model_type", "mlp"),
            d_model=self.model_config.setdefault("d_model", 64),
            cycle=self.cycle

        )
        
        model = Model(configs).to(self.device)
        
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 1)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
        self.patience = self.model_config.setdefault("patience", 3)

        self.scaler = None

        if self.verbose:
            print(f"Model: {model.__class__.__name__}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    
    def _preprocess_batch(self, batch_x):
        """Add feature dimension to input if needed."""
        # If model requires a feature dimension for input
        if hasattr(self.model, 'input_size') and self.model.input_size > 0:
            if batch_x.dim() == 2:  # [batch_size, seq_length]
                batch_x = batch_x.unsqueeze(2)  # [batch_size, seq_length, input_size=1]
        return batch_x
    
    def fit(self, data_df, val_ratio=0.25, norm=True):
        """Fit the model given the training data (pd.DataFrame)"""

        if not hasattr(self, "lradj_type"):
            self.lradj_type = "type1"

        self.norm = norm
        # split into training and validation set
        train_loader, val_loader = self._prepare_train_val_data(data_df, val_ratio=val_ratio)

        self.train_loader, self.val_loader = train_loader, val_loader

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        best_val_loss = float('inf')
        best_model = None
        patience_counter = 0
        train_losses = []
        val_losses = []
        
        start_time = time.time()

        print(f"train shape: {self.X_train.shape} | val shape: {self.X_val.shape}")
        
        # self.num_epochs = 1 # FIXME: testing purpose, set to 1 epoch
        
        for epoch in range(self.num_epochs):
            # Training
            train_loss = self._train_epoch(self.model, train_loader, optimizer, criterion)

            train_losses.append(train_loss)
            
            # Validation
            val_loss = self._validate_epoch(self.model, val_loader, criterion)
            val_losses.append(val_loss)
            
            if self.verbose and (epoch % 1 == 0 or epoch == self.num_epochs - 1):
                print(f"Epoch {epoch+1}/{self.num_epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f},  Time (per Epoch): {(time.time()-start_time) / (epoch+1)}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                # best_model = self.model.state_dict().copy() # shallow copy will cause bug
                best_model = copy.deepcopy(self.model.state_dict()) 
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    if self.verbose:
                        print(f"Early stopping at epoch {epoch+1}")
                    break

            self._adjust_learning_rate(optimizer=optimizer, 
                                       epoch=epoch+1, 
                                       learning_rate=self.learning_rate,
                                       lradj_type=self.lradj_type)
            
        training_time = time.time() - start_time
        
        if self.verbose:
            print(f"Training completed in {training_time:.2f} seconds")
        
        # Load best model
        self.model.load_state_dict(best_model)
        
        self.training_log = {
            'model': self.model,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'training_time': training_time,
            'epochs_trained': epoch + 1,
            'best_val_loss': best_val_loss
        }

        return self
    
    def _prepare_train_val_data(self, data_df, val_ratio=0.25):
        """prepare train validation split per series id"""


        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df)
            print("Transform wide table to long table.")


        X_list_train, y_list_train, Xm_list_train, ym_list_train, fcts_list_train, win_ids_train = [], [], [], [], [], []
        X_list_val, y_list_val, Xm_list_val, ym_list_val, fcts_list_val, win_ids_val = [], [], [], [], [], []
        cycle_index_train, cycle_index_val = [], []
        self.history_timesteps_dict = {}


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
            

            train_set = DeepLearningTimeSeriesDataset(data_df=train_df,
                                                    seq_length=self.seq_len,
                                                    label_length=self.label_len, 
                                                    pred_length=self.pred_len,
                                                    norm=self.norm,
                                                    freq=self.freq)
        
            X_train, y_train, X_mark_train, y_mark_train, fcts_train, scaler = train_set.get_data()
            self.scalers[sid] = scaler

            X_list_train.append(X_train)
            y_list_train.append(y_train)
            Xm_list_train.append(X_mark_train)
            ym_list_train.append(y_mark_train)
            fcts_list_train.append(fcts_train)
            # add cycle index for training data
            cycle_index_train.append((np.arange(len(X_train)) + self.seq_len) % self.cycle)  


            val_set = DeepLearningTimeSeriesDataset(data_df=val_df,
                                                seq_length=self.seq_len, 
                                                label_length=self.label_len,
                                                pred_length=self.pred_len,
                                                scaler=scaler,
                                                norm=self.norm,
                                                freq=self.freq
                                                )
        
        
        
            X_val, y_val, X_mark_val, y_mark_val, fcts_val,  _ = val_set.get_data()

            X_list_val.append(X_val)
            y_list_val.append(y_val)
            Xm_list_val.append(X_mark_val)
            ym_list_val.append(y_mark_val)
            fcts_list_val.append(fcts_val)
            # add cycle index for validation data
            cycle_index_val.append((np.arange(len(X_val)) + len(X_train) + self.seq_len) % self.cycle)

            # record the history timesteps for this sid (used for indexing cycle index in the future/test data)
            self.history_timesteps_dict[sid] = len(X_train) + len(X_val)

        # concatenate across sid
        self.X_train = np.concatenate(X_list_train, axis=0)
        self.y_train = np.concatenate(y_list_train, axis=0)
        self.X_mark_train = np.concatenate(Xm_list_train, axis=0)
        self.y_mark_train = np.concatenate(ym_list_train, axis=0)
        self.fcts_train = np.concatenate(fcts_list_train, axis=0)
        self.cycle_index_train = np.concatenate(cycle_index_train, axis=0)
        

        self.X_val = np.concatenate(X_list_val, axis=0)
        self.y_val = np.concatenate(y_list_val, axis=0)
        self.X_mark_val = np.concatenate(Xm_list_val, axis=0)
        self.y_mark_val = np.concatenate(ym_list_val, axis=0)
        self.fcts_val = np.concatenate(fcts_list_val, axis=0)
        self.cycle_index_val = np.concatenate(cycle_index_val, axis=0)
        
        self.scaler = scaler # last series only, see self.scalers for all series


        train_dataset = TensorDataset(torch.tensor(self.X_train).float(), 
                                      torch.tensor(self.y_train).float(),
                                      torch.tensor(self.X_mark_train).float(), 
                                      torch.tensor(self.y_mark_train).float(),
                                      torch.tensor(self.cycle_index_train).long()
                                      )
        val_dataset = TensorDataset(torch.tensor(self.X_val).float(), 
                                    torch.tensor(self.y_val).float(),
                                    torch.tensor(self.X_mark_val).float(), 
                                    torch.tensor(self.y_mark_val).float(),
                                    torch.tensor(self.cycle_index_val).long()
                                    )
        
        train_loader = DataLoader(train_dataset, 
                                  batch_size=self.batch_size, 
                                  shuffle=True,
                                  drop_last=False)
        val_loader = DataLoader(val_dataset, 
                                batch_size=self.batch_size, 
                                shuffle=False,
                                drop_last=False)
        

        return train_loader, val_loader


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


        X_list, y_list, Xm_list, ym_list, fcts_list, win_ids = [], [], [], [], [], []
        cycle_index_test = []

        self._test_scalers = {}

        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

            # generate sequence (sliding window w/ stride=1)
            test_set = DeepLearningTimeSeriesDataset(
                data_df=df_sid,
                seq_length=self.seq_len,
                label_length=self.label_len,
                pred_length=self.pred_len,
                scaler=self._series_scaler(sid),
                sampling="none",                     # sampling is handled by rolling_strategy below
                sampling_rate=1.0,
                norm=self.rolling_norm,
                random_state=self.random_state,
                freq=self.freq,
            )
            X_i, y_i, Xm_i, ym_i, fcts_i, scaler_i = test_set.get_data()  # fcts_i aligns 1:1 with windows for this id
            self._test_scalers[sid] = scaler_i
            self.feat_col_name = test_set.get_feature_col_name()

            # calculate the cycle index based on the history timesteps if any
            cycle_index_test_i = None
            if sid in self.history_timesteps_dict:
                cycle_index_test_i = (np.arange(len(X_i)) + self.history_timesteps_dict[sid] + self.seq_len) % self.cycle
            else:
                cycle_index_test_i = (np.arange(len(X_i)) + self.seq_len) % self.cycle
            if X_i is None or len(X_i) == 0:
                raise ValueError(f"Test data sequences are not generated properly given id={sid}.")
            
            # Apply rolling sampler for each series (if provided)
            if getattr(self, "rolling_strategy", None) is not None:
                X_i = self.rolling_strategy.sample(X_i)
                y_i = self.rolling_strategy.sample(y_i)
                Xm_i = self.rolling_strategy.sample(Xm_i)
                ym_i = self.rolling_strategy.sample(ym_i)
                fcts_i = self.rolling_strategy.sample(fcts_i)
                cycle_index_test_i = self.rolling_strategy.sample(cycle_index_test_i)

            X_list.append(X_i)
            y_list.append(y_i)
            Xm_list.append(Xm_i)
            ym_list.append(ym_i)
            fcts_list.append(fcts_i)
            win_ids.extend([sid] * len(X_i))
            cycle_index_test.append(cycle_index_test_i)

        if not X_list:
            raise ValueError("No test windows could be created from the provided dataframe.")

        # Concatenate across ids
        self.X_test = np.concatenate(X_list, axis=0)
        self.y_test = np.concatenate(y_list, axis=0)
        self.X_mark_test = np.concatenate(Xm_list, axis=0)
        self.y_mark_test = np.concatenate(ym_list, axis=0)
        self.fcts_test = np.concatenate(fcts_list, axis=0)
        self.window_ids_test = np.array(win_ids)
        self.cycle_index_test = np.concatenate(cycle_index_test, axis=0)

        # Torch dataset/loader
        test_dataset = TensorDataset(
            torch.tensor(self.X_test).float(),
            torch.tensor(self.y_test).float(),
            torch.tensor(self.X_mark_test).float(),
            torch.tensor(self.y_mark_test).float(),
            torch.tensor(self.cycle_index_test).long()
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
        )

        return test_loader
    
    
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

        X_list, y_list, Xm_list, ym_list, fcts_list, win_ids = [], [], [], [], [], []
        future_dfs = []
        cycle_index_test = []
        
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
            test_set = DeepLearningTimeSeriesDataset(
                data_df=df_sid_ext,
                seq_length=self.seq_len,
                label_length=self.label_len,
                pred_length=self.pred_len,
                scaler=self._series_scaler(sid),
                sampling="none",                 
                sampling_rate=1.0,
                norm=getattr(self, "norm", False),
                random_state=self.random_state,
                freq=self.freq,
            )
            X_i, y_i, Xm_i, ym_i, fcts_i, scaler_i = test_set.get_data()  # fcts_i aligns 1:1 with windows for this id
            self._test_scalers[sid] = scaler_i
            self.feat_col_name = test_set.get_feature_col_name()

            if X_i is None or len(X_i) == 0:
                raise ValueError(f"Test data sequences are not generated properly given id={sid}.")
            
            if len(X_i[-1]) < self.seq_len:
                raise ValueError(f"Test data sequences are not long enough ({len(X_i[-1])}) compared with seq_len={self.seq_len}.")

            # non-rolling, fetch the last window
            X_list.append([X_i[-1]])
            y_list.append([y_i[-1]])
            Xm_list.append([Xm_i[-1]])
            ym_list.append([ym_i[-1]])
            fcts_list.append([fcts_i[-1]])
            win_ids.extend([sid])
            if sid in self.history_timesteps_dict:
                cycle_index_test.append([(self.history_timesteps_dict[sid] + self.seq_len) % self.cycle])
            else:
                cycle_index_test.append([(self.seq_len + 1) % self.cycle])

            
        if not X_list:
            raise ValueError("No test windows could be created from the provided dataframe.")

        # Concatenate across ids
        self.X_test = np.concatenate(X_list, axis=0)
        self.y_test = np.concatenate(y_list, axis=0)
        self.X_mark_test = np.concatenate(Xm_list, axis=0)
        self.y_mark_test = np.concatenate(ym_list, axis=0)
        self.fcts_test = np.array(fcts_list)
        self.window_ids_test = np.array(win_ids)
        self.cycle_index_test = np.array(cycle_index_test)
        
        # concatenate all future dfs
        self.future_df_all = pd.concat(future_dfs, ignore_index=True)

        # Torch dataset/loader
        test_dataset = TensorDataset(
            torch.tensor(self.X_test).float(),
            torch.tensor(self.y_test).float(),
            torch.tensor(self.X_mark_test).float(),
            torch.tensor(self.y_mark_test).float(),
            torch.tensor(self.cycle_index_test).long()
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
        )

        return test_loader


    def _train_epoch(self, model, train_loader, optimizer, criterion):
        """Train the model for one epoch."""
        model.train()
        epoch_loss = 0

        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle_index) in enumerate(train_loader):

            # batch_x shape: [batch_size, seq_len, n_vars]
            batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
            batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device)
            batch_cycle_index = batch_cycle_index.to(self.device)

            batch_x = self._preprocess_batch(batch_x)
            
            optimizer.zero_grad()

        
            dec_inp = torch.zeros_like(batch_y[:, -self.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :self.label_len, :], dec_inp], dim=1).float().to(self.device)

            # if i == 0:
            #     print(f"train 0: ")
            #     print(f"batch_x: {batch_x.shape} | {batch_x[0,:2,:]}")
            #     print(f"batch_x_mark: {batch_x_mark.shape} | {batch_x_mark[0,:2,:]}")

            #     print(f"batch_y: {batch_y.shape} | {batch_y[0,-2:,:]}")
            #     print(f"batch_y_mark: {batch_y_mark.shape} | {batch_y_mark[0,-2:,:]}")

            outputs = model(batch_x, batch_cycle_index, batch_x_mark, dec_inp, batch_y_mark)

            # print("time: ", time.time() - start_time)
            outputs = outputs[:, -self.pred_len:, :]
            batch_y = batch_y[:, -self.pred_len:, :].to(self.device)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()            
        
        return epoch_loss / len(train_loader)
    
    def _validate_epoch(self, model, val_loader, criterion):
        """Validate the model for one epoch."""
        model.eval()
        epoch_loss = 0
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle_index) in enumerate(val_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device)
                batch_cycle_index = batch_cycle_index.to(self.device)
                batch_x = self._preprocess_batch(batch_x)
                
                dec_inp = torch.zeros_like(batch_y[:, -self.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.label_len, :], dec_inp], dim=1).float().to(self.device)

                # if i == 0:
                #     print(f"validate 0: ")
                #     print(f"batch_x: {batch_x.shape} | {batch_x[0,:2,:]}")
                #     print(f"batch_x_mark: {batch_x_mark.shape} | {batch_x_mark[0,:2,:]}")

                #     print(f"batch_y: {batch_y.shape} | {batch_y[0,-2:,:]}")
                #     print(f"batch_y_mark: {batch_y_mark.shape} | {batch_y_mark[0,-2:,:]}")
                
                outputs = model(batch_x, batch_cycle_index, batch_x_mark, dec_inp, batch_y_mark)

                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :].to(self.device)
                loss = criterion(outputs, batch_y)
                epoch_loss += loss.item()


        
        return epoch_loss / len(val_loader)
    
    def predict(self, context_df, return_type="dataframe"):
        """One step prediction across IDs. No rolling."""

        # prepare test dataloader
        test_loader = self._prepare_test_data(context_df)

        print(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        # set model to evaluation mode
        self.model.eval()

        # saving model output and ground truth
        preds = []
        trues = []
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle_index) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device) # add time features
                batch_cycle_index = batch_cycle_index.to(self.device)
                batch_x = self._preprocess_batch(batch_x)
                
                # add decoding input
                dec_inp = torch.zeros_like(batch_y[:, -self.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.label_len, :], dec_inp], dim=1).float().to(self.device)
                            
                outputs = self.model(batch_x, batch_cycle_index, batch_x_mark, dec_inp, batch_y_mark)
                
                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()



                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)


        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        preds = self._inverse_scale(preds, self.window_ids_test)

        return_type = return_type.lower()
        if return_type == "array":
            return preds.astype(np.float32)
        
        elif return_type == "dataframe":

            # prepare prediction df based on previously generated future_df

            future_df_pred = self.future_df_all.copy()
            future_df_pred['data'] = preds.flatten()
            future_df_pred = long_to_wide(future_df_pred)
        else:
            assert return_type in ["array", "dataframe"]

        return future_df_pred
    
    def rolling_predict(self, 
                        data_df, 
                        rolling_strategy=None,
                        norm=None,
                        return_type="array"):
        """Multi step prediction across IDs. Rolling."""

        # load rolling (sampling) strategy
        self.rolling_strategy = rolling_strategy
        self.rolling_norm = self._resolve_rolling_norm(norm)

        # prepare test dataloader
        test_loader = self._prepare_test_data_rolling(data_df)

        print(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        # set model to evaluation mode
        self.model.eval()

        # saving model output and ground truth
        preds = []
        trues = []
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle_index) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device) # add time features
                batch_cycle_index = batch_cycle_index.to(self.device)
                batch_x = self._preprocess_batch(batch_x)
                
                # add decoding input
                dec_inp = torch.zeros_like(batch_y[:, -self.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.label_len, :], dec_inp], dim=1).float().to(self.device)


                # if i == 0:
                #     print(f"test 0: ")
                #     print(f"batch_x: {batch_x.shape} | {batch_x[0,:2,:]}")
                #     print(f"batch_x_mark: {batch_x_mark.shape} | {batch_x_mark[0,:2,:]}")

                #     print(f"batch_y: {batch_y.shape} | {batch_y[0,-2:,:]}")
                #     print(f"batch_y_mark: {batch_y_mark.shape} | {batch_y_mark[0,-2:,:]}")
                            
                outputs = self.model(batch_x, batch_cycle_index, batch_x_mark, dec_inp, batch_y_mark)
                
                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()



                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)


        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        # print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        if self.inverse and self.rolling_norm:
            preds = self._inverse_scale(preds, self.window_ids_test)
            trues = self._inverse_scale(trues, self.window_ids_test)

        if self.verbose and preds.size > 0:
            print(f"Predictions shape: {preds.shape}, True values shape: {trues.shape}")
        

        if return_type == "array":
            return preds.astype(np.float32), trues.astype(np.float32)
        
        elif return_type == "dataframe":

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
            

    def _adjust_learning_rate(self, optimizer, epoch, learning_rate, lradj_type='type1'):

        # lr = args.learning_rate * (0.2 ** (epoch // 2))
        if lradj_type == 'type1':
            lr_adjust = {epoch: learning_rate * (0.5 ** ((epoch - 1) // 1))}
        elif lradj_type == 'type2':
            lr_adjust = {
                2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
                10: 5e-7, 15: 1e-7, 20: 5e-8
            }
        elif lradj_type == 'type3':
            lr_adjust = {epoch: learning_rate}
        if epoch in lr_adjust.keys():
            lr = lr_adjust[epoch]
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            print('Updating learning rate to {}'.format(lr))

