from pytskit._not_included import require_model
import time
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Any, Tuple
import torch

from ...data.data_utils import split_time
from ...utils.utils import long_to_wide, wide_to_long, detect_format
from .deeplearning_base import DeepLearningForecaster
from ..base import register
from ...models.tirex_utils import ForecastModel, load_model

@register("tirex")
class TiRexForecaster(DeepLearningForecaster):
    """
    TiRex — Zero-shot time series forecasting with enhanced in-context learning.

    Overview:
        TiRex is a foundation model designed to perform accurate zero-shot forecasting
        across both short and long horizons by leveraging improved in-context learning
        mechanisms. Instead of model-specific fine-tuning, TiRex conditions directly
        on past time-series segments, enabling adaptation to new datasets without
        retraining. Its architectural refinements improve context utilization and
        stability, making TiRex a strong universal forecaster for diverse temporal
        patterns and forecasting ranges.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Length of the input context window.
    pred_len : int, default=96
        Forecasting horizon.
    label_len : int, default=0
        Placeholder for compatibility.
    device : str, optional
        Computation device identifier (e.g., "cuda", "cpu").

    model_config : dict, optional
        Dictionary of model hyperparameters. Relevant keys include:
        - model : str  
        - batch_size : int  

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
        Strategy used to sample training windows.
    sampling_rate : float, default=1.0
        Fraction of windows used during sampling.
    verbose : bool, default=True
        Whether to print training logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Auer, A., Podest, P., Klotz, D., Böck, S., Klambauer, G., & Hochreiter, S. (2025).
           *TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning.*  
           NeurIPS 2025.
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
        
        require_model("TiRex")
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        self.verbose = verbose
        self.device = device
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.model_config = model_config
        self.num_features = num_features

        # Set default model parameters if none provided
        if model_config is None:
            self.model_config = {
                "model": "TiRex",
                "task_name": "long_term_forecast",
                "fcst_type": "mean"
            }
        else:
            self.model_config = model_config

        self.dataset_config = dataset_config
        self.model_config['freq'] = self.dataset_config.setdefault("frequency", 't')
        self.freq = self.model_config['freq']
        
        self.results = None
        self.predictor = None
        self.scaler = None
        self.historical_data = None
        
        if self.verbose:
            model_name = self.model_config.get('model_name', 'TabPFN')
            print(f"Initializing {model_name} forecaster")
            print(f"Sequence length: {self.seq_len}, Prediction length: {self.pred_len}")
            

    def _prepare_train_val_data(self, data_df, val_ratio=0.25):
        """prepare train validation split per series id"""

        pass



    def fit(self, data_df, val_ratio=0.25, norm=True):
        
        """perform zero-shot forecasting. No need for training"""
        self._initialize_model()

        return self

    def _initialize_model(self):

        self.model: ForecastModel = load_model("NX-AI/TiRex")
        self.batch_size = self.model_config.setdefault("batch_size", 16)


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
                
                # batch_x: (batch_size, seq_len, n_channels)
                batch_size, seq_len, n_channels = batch_x.shape
                batch_x_all_channel = batch_x.permute(0,2,1).reshape(-1, self.seq_len)

                # # check data values 
                # if i == 0:
                #     print(f"test 0: ")
                #     print(f"batch_x: {batch_x.shape} | {batch_x[0,:2,:]}")
                #     print(f"batch_x_mark: {batch_x_mark.shape} | {batch_x_mark[0,:2,:]}")

                #     print(f"batch_y: {batch_y.shape} | {batch_y[0,-2:,:]}")
                #     print(f"batch_y_mark: {batch_y_mark.shape} | {batch_y_mark[0,-2:,:]}")
                #     print(f"batch_y (top5): {batch_y.shape} | {batch_y[0,self.label_len:self.label_len+5,:]}")
                #     print(f"batch_y (top5): {batch_y.shape} | {batch_y[1,self.label_len:self.label_len+5,:]}")
                    
                            
                quantiles, mean = self.model.forecast(context=batch_x_all_channel, 
                                              prediction_length=self.pred_len)
                
                if self.model_config["fcst_type"] == "mean":
                    outputs = mean.reshape(batch_size, n_channels, self.pred_len)
                    outputs = outputs.permute(0,2,1)
                else:
                    raise ValueError("Currently not support quantile forecasting. Only support point forecasting ('fcst_type'=='mean').")

                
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
    

