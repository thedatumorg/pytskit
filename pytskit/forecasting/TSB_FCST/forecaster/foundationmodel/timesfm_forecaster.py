import time
import torch
import pandas as pd
import numpy as np

# import timesfm locally
from ...models.timesfm.timesfm_model import TimesFM_2p5_200M_torch
from ...models.timesfm.timesfm_configs import ForecastConfig

from ...data.data_utils import split_time
from ...data.dataset import DeepLearningTimeSeriesDataset
from ...utils.utils import long_to_wide, wide_to_long, detect_format
from .deeplearning_base import DeepLearningForecaster

from ..base import register

import torch.nn.functional as F

@register("timesfm")
class TimesFMForecaster(DeepLearningForecaster):
    """
    TimesFM — Decoder-only foundation model for universal time-series forecasting.

    Overview:
        TimesFM is a pretrained decoder-only foundation model designed for zero-shot
        and few-shot time-series forecasting across diverse domains. It uses a
        tokenization scheme that maps numerical time-series segments into a compact
        representation suitable for large-scale language-model–style training, enabling
        strong generalization without task-specific fine-tuning. The model supports
        long context windows, multi-horizon forecasting, continuous quantile outputs,
        and robustness features such as quantile-crossing correction and flip invariance.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Input context window length.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Placeholder for compatibility.
    device : str, optional
        Computation device ("cuda", "cpu", etc.).

    model_config : dict, optional
        Dictionary of model hyperparameters, including:
        - pretrained_path : str  
        - max_context : int  
        - max_horizon : int  
        - batch_size : int  
        - normalize_inputs : bool  
        - use_continuous_quantile_head : bool  
        - force_flip_invariance : bool  
        - infer_is_positive : bool  
        - fix_quantile_crossing : bool  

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
        Strategy for selecting training windows.
    sampling_rate : float, default=1.0
        Fraction of windows kept during sampling.
    verbose : bool, default=True
        Whether to output training logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Das, A., Kong, W., Sen, R., & Zhou, Y. (2024).
           *A Decoder-Only Foundation Model for Time-Series Forecasting.*  
           Proceedings of the 41st International Conference on Machine Learning (ICML).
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
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len=0
        self.verbose = verbose
        self.device = device
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.model_config = model_config
        self.dataset_config = dataset_config
        self.num_features = num_features

        self.min_required_length = 10  # minimum required length for TimesFM input

        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Set default model parameters if none provided
        if model_config is None:
            self.model_config = {
                "model": "timesfm",      
                "pretrained_path": "google/timesfm-2.5-200m-pytorch",
                "max_context": 1024,
                "max_horizon": 256,
                "normalize_inputs": True,
                "use_continuous_quantile_head": True,
                "force_flip_invariance": True,
                "infer_is_positive": True,
                "fix_quantile_crossing": True
            }
        else:
            self.model_config = model_config
        
        self.freq = self.dataset_config.setdefault("frequency", 't')        
        self.model_config['freq'] = self.freq
        self.fcst_type = self.model_config.setdefault("fcst_type", "point")
        self.batch_size = self.model_config.setdefault("batch_size", 16)
        
        self.results = None
        self.predictor = None
        self.scaler = None
        self.historical_data = None
        
        if self.verbose:
            model_name = self.model_config.get('model_name', 'Toto')
            print(f"Initializing {model_name} forecaster")
            print(f"Sequence length: {self.seq_len}, Prediction length: {self.pred_len}")
            

    def _prepare_train_val_data(self, data_df, val_ratio=0.25):
        """prepare train validation split per series id"""

        pass

    def _initialize_model(self):
        """Initialize TimesFM pretrained model"""

        # import timesfm from given pretrained path (Huggingface recommented)
        model = TimesFM_2p5_200M_torch.from_pretrained(self.model_config.get("pretrained_path", "google/timesfm-2.5-200m-pytorch"))

        model.compile(
            ForecastConfig(
                max_context=self.seq_len,
                max_horizon=self.model_config.setdefault("max_horizon", 256),
                normalize_inputs=self.model_config.setdefault("normalize_inputs", True),
                use_continuous_quantile_head=self.model_config.setdefault("use_continuous_quantile_head", True),
                force_flip_invariance=self.model_config.setdefault("force_flip_invariance", True),
                infer_is_positive=self.model_config.setdefault("infer_is_positive", True),
                fix_quantile_crossing=self.model_config.setdefault("fix_quantile_crossing", True),
            )
        )

        self.model = model


    def fit(self, data_df, val_ratio=0.25, norm=True):
        
        """perform zero-shot forecasting. No need for training"""
        self._initialize_model()
        print("Initialize TimesFM model for Zero-shot forecasting.")

        return self

    

    def _build_batch_for_timesfm(self, batch_x):
        

        # prepare input series
        batch_size, seq_len, n_channels = batch_x.shape
        batch_x = batch_x.contiguous().permute(0,2,1) # batch_size, n_channels, seq_len

        inputs_batch = batch_x.reshape(batch_size * n_channels, seq_len)
        inputs_batch = inputs_batch.detach().cpu().numpy()

        return inputs_batch


    def _make_prediction(self, batch_x):
        """Make prediction for a single batch"""

        # reshape back to (batch_size, seq_len, n_channels)
        batch_size, seq_len, n_channels = batch_x.shape
        batch_x_input = self._build_batch_for_timesfm(batch_x)

        # print(">>> batch_x_input shape for TimesFM: ", batch_x_input.shape)
        # print(">>> batch: ", batch_x_input)

        # current_length = batch_x_input.shape[1] 

        # if current_length < self.min_required_length:
        #     # Calculate how many zeros are needed for left-padding
        #     padding_needed = self.min_required_length - current_length
            
        #     padding_dims = (
        #         (0, 0),                       # Axis 0 (Batch): No padding
        #         (padding_needed, 0),          # Axis 1 (Sequence/Context_Len): Pad 'padding_needed' on the LEFT (before), 0 on the RIGHT (after)
        #         # (0, 0)                        # Axis 2 (Channels): No padding
        #     )
            
        #     # Use numpy.pad()
        #     batch_x_input = np.pad(
        #         batch_x_input, 
        #         padding_dims, 
        #         mode='constant', 
        #         constant_values=0.0
        #     )
            
        #     print(f"PADDED input from length {current_length} to {self.min_required_length}. final shape: {batch_x_input.shape}")
        
        point_forecast, quantile_forecast = self.model.forecast(
            horizon=self.pred_len,
            inputs=batch_x_input, # channel-independent reshape
        )

        # numpy output
        if self.fcst_type in ["point", "mean"]:
            
            output = point_forecast.reshape(batch_size, n_channels, self.pred_len)
            output = np.transpose(output, (0, 2, 1))
        elif self.fcst_type in ["prob", "probalistic"]:
            output = quantile_forecast.reshape(batch_size, n_channels, self.pred_len, -1)
            output = np.transpose(output, (0, 2, 1, 3))
        return output



    def predict(self, context_df, return_type="dataframe"):
        """One step prediction across IDs. No rolling."""

        # prepare test dataloader
        test_loader = self._prepare_test_data(context_df)

        print(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        # saving model output and ground truth
        preds = []
        trues = []
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                

                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device) # add time features
                batch_x = self._preprocess_batch(batch_x)
                
                print(f"---Forecasting {i} batch, shape of {batch_x.shape}---")
                
                # batch_x: (batch_size, seq_len, n_channels)
                batch_size, seq_len, n_channels = batch_x.shape
                
                outputs = self._make_prediction(batch_x)
                
                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]
                outputs = outputs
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

        # saving model output and ground truth
        preds = []
        trues = []
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device) # add time features
                batch_x = self._preprocess_batch(batch_x)

                print(f"---Forecasting {i} batch, shape of {batch_x.shape}---")
                
                # batch_x: (batch_size, seq_len, n_channels)
                batch_size, seq_len, n_channels = batch_x.shape
                
                outputs = self._make_prediction(batch_x)
                

                # # check data values 
                # if i == 0:
                #     print(f"test 0: ")
                #     print(f"batch_x: {batch_x.shape} | {batch_x[0,:2,:]}")
                #     print(f"batch_x_mark: {batch_x_mark.shape} | {batch_x_mark[0,:2,:]}")

                #     print(f"batch_y: {batch_y.shape} | {batch_y[0,-2:,:]}")
                #     print(f"batch_y_mark: {batch_y_mark.shape} | {batch_y_mark[0,-2:,:]}")
                #     print(f"batch_y (top5): {batch_y.shape} | {batch_y[0,self.label_len:self.label_len+5,:]}")
                #     print(f"batch_y (top5): {batch_y.shape} | {batch_y[1,self.label_len:self.label_len+5,:]}")

                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]
                outputs = outputs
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


