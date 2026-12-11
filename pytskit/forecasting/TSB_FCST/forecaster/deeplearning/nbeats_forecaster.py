import time
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from types import SimpleNamespace


from ...data.data_utils import split_time
from ...data.dataset import DeepLearningTimeSeriesDataset
from .deeplearning_base import DeepLearningForecaster


from ..base import register
from pytskit.forecasting.utils import long_to_wide


@register("nbeats", "n-beats")
class NBeatsForecaster(DeepLearningForecaster):
    """
    N-BEATS — Neural Basis Expansion Analysis for interpretable forecasting.

    N-BEATS is a deep forecasting architecture built from stacks of fully connected 
    blocks that learn trend and seasonal basis expansions in a purely MLP-based, 
    backward–forward residual framework.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Provided for API compatibility; N-BEATS does not use decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster 
        selects "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the N-BEATS model. Supported keys include:

        - ``model`` (str): Model identifier, e.g., "nbeats".
        - ``num_epochs`` (int): Training iterations.
        - ``learning_rate`` (float): Optimizer learning rate.
        - ``batch_size`` (int): Training batch size.
        - ``loss`` (str): Loss function to optimize (e.g., "mse").
        - ``nb_blocks_per_stack`` (int): Number of blocks per stack.
        - ``thetas_dim`` (list of int): Dimensionality of basis parameters.
        - ``share_weights_in_stack`` (bool): Whether blocks share weights.
        - ``hidden_layer_units`` (int): Hidden dimension of FC layers.

        See ``pytskit/forecasting/TSB_FCST/configs/model_config.json`` 
        for an example configuration.
    dataset_config : dict, optional
        Dataset configuration containing keys such as:

        - ``dataset`` (str): Name or identifier of the dataset.
        - ``frequency`` (str): Sampling frequency (e.g., "h").

    inverse : bool, default=False
        Whether ``rolling_predict`` returns values in the original scale.
        ``predict`` always does.
    sampling : str, default='none'
        Sampling strategy used during training dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples used when sampling is enabled.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Oreshkin, B., Carpov, D., Chapados, N., & Bengio, Y. (2020).
           "N-BEATS: Neural Basis Expansion Analysis for Interpretable Time 
           Series Forecasting." International Conference on Learning 
           Representations (ICLR).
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
                "model": "nbeats",
                "num_epochs": 10,
                "learning_rate": 0.0001,
                "batch_size": 32,
                "loss": "mse",
                "optimizer": "adam",
                "nb_blocks_per_stack": 3,
                "thetas_dim": [4, 8],
                "share_weights_in_stack": False,
                "hidden_layer_units": 256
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

        from ...models.Nbeats import NBeatsNet

        configs = SimpleNamespace(
            device=self.device,
            backcast_length=self.seq_len,
            forecast_length=self.pred_len,
            nb_blocks_per_stack=self.model_config.setdefault("nb_blocks_per_stack", 3),
            thetas_dim=tuple(self.model_config.setdefault("thetas_dim", (4,8))),
            share_weights_in_stack=self.model_config.setdefault("share_weights_in_stack", False),
            hidden_layer_units=self.model_config.setdefault("hidden_layer_units", 256)
        )
        
        configs_dict = vars(configs)

        model = NBeatsNet(**configs_dict).to(self.device)
        
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 1)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')
        self.loss_type = self.model_config.setdefault("loss", "mse")
        self.opt_type = self.model_config.setdefault("optimizer", "adam")

        self.scaler = None

        if self.verbose:
            print(f"Model: {model.__class__.__name__}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    
    def fit(self, data_df, val_ratio=0.25, norm=True):
        """Fit the model given the training data (pd.DataFrame)"""

        self.norm = norm
        # split into training and validation set
        train_loader, val_loader = self._prepare_train_val_data(data_df, val_ratio=val_ratio)

        self.train_loader, self.val_loader = train_loader, val_loader

        x_train = torch.tensor(self.X_train).to(self.device)
        y_train = torch.tensor(self.y_train).to(self.device)
        x_val = torch.tensor(self.X_val).to(self.device)
        y_val = torch.tensor(self.y_val).to(self.device)
    
        
        start_time = time.time()

        print(f"x_train shape: {self.X_train.shape} | y_train shape: {self.y_train.shape}")
        print(f"x_val shape: {self.X_val.shape} | y_val shape: {self.y_val.shape}")
        
        self.model.compile(loss=self.loss_type, 
                           optimizer=self.opt_type, 
                           learning_rate=self.learning_rate)

        self.model.fit(x_train, 
                       y_train[:, -self.pred_len:,:], # adapt for label_len dataloader
                       validation_data=(x_val, y_val[:, -self.pred_len:,:]), 
                       epochs=self.num_epochs, 
                       batch_size=self.batch_size)

        return self
    
    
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
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                # load batch data
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device) # add time features
                batch_x = self._preprocess_batch(batch_x)
                
                # model prediction
                outputs = self.model.predict(batch_x)   
                
                # fetch the forecasting results with correct horizon (pred_len)
                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]
                # outputs = outputs.detach().cpu().numpy() # already numpy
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
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device) # add time features
                batch_x = self._preprocess_batch(batch_x)
                
                

                # if i == 0:
                #     print(f"test 0: ")
                #     print(f"batch_x: {batch_x.shape} | {batch_x[0,:2,:]}")
                #     print(f"batch_x_mark: {batch_x_mark.shape} | {batch_x_mark[0,:2,:]}")

                #     print(f"batch_y: {batch_y.shape} | {batch_y[0,-2:,:]}")
                #     print(f"batch_y_mark: {batch_y_mark.shape} | {batch_y_mark[0,-2:,:]}")
                            
                # model prediction
                outputs = self.model.predict(batch_x)   
                
                # fetch the forecasting results with correct horizon (pred_len)
                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]
                # outputs = outputs.detach().cpu().numpy() # already numpy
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
    

