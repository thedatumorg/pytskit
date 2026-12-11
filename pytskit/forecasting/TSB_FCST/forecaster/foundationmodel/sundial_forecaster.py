import time
import torch
import pandas as pd
import numpy as np

from transformers import AutoModelForCausalLM
from .deeplearning_base import DeepLearningForecaster

from ..base import register

@register("sundial")
class SundialForecaster(DeepLearningForecaster):

    """
    Sundial — Large-scale time-series foundation model for universal forecasting.

    Overview:
        Sundial is a family of highly capable time-series foundation models designed
        to provide strong zero-shot, few-shot, and finetuned performance across
        forecasting, imputation, anomaly detection, and other temporal tasks.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Length of the input context window.
    pred_len : int, default=96
        Forecasting horizon.
    label_len : int, default=0
        Additional conditioning length for certain model variants.
    device : str, optional
        Device identifier such as "cuda" or "cpu".

    model_config : dict, optional
        Dictionary of model hyperparameters. Supported keys include:
        - model : str  
        - pretrained_path : str  
        - fcst_type : str  
        - num_samples : int  
        - batch_size : int  

        See ``pytskit/forecasting/TSB_FCST/configs/model_config.json`` for examples.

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
        Proportion of sampled windows.
    verbose : bool, default=True
        Whether to print progress logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Liu, Y., Qin, G., Shi, Z., Chen, Z., Yang, C., Huang, X., Wang, J., & Long, M. (2025).
           *Sundial: A Family of Highly Capable Time Series Foundation Models.*  
           Forty-second International Conference on Machine Learning (ICML).
           https://openreview.net/forum?id=LO7ciRpjI5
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

        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Set default model parameters if none provided
        if model_config is None:
            self.model_config = {
                "model": "sundial",
                "pretrained_path": 'thuml/sundial-base-128m',
                "fcst_type": "point",
                "num_samples": 20,   
                "batch_size": 16
            }
        else:
            self.model_config = model_config
        
        self.freq = self.dataset_config.setdefault("frequency", 't')        
        self.model_config['freq'] = self.freq
        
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
        """Initialize toto pretrained model"""

        # check the model_config
        self.model_config["num_samples"] = self.model_config.get("num_samples", 20)
        self.model_config["pretrained_path"] = self.model_config.get("pretrained_path", "thuml/sundial-base-128m")
        self.model_config["fcst_type"] = self.model_config.get("fcst_type", "point")
        self.batch_size = self.model_config.setdefault("batch_size", 16)

        # initialize sundial from pretrained path
        model = AutoModelForCausalLM.from_pretrained(self.model_config["pretrained_path"], trust_remote_code=True)
        model.to(self.device)

        self.model = model


    def fit(self, data_df, val_ratio=0.25, norm=True):
        
        """perform zero-shot forecasting. No need for training"""
        self._initialize_model()
        print("Initialize model for Zero-shot forecasting.")

        return self

    

    def _check_batch(self, batch_x):
        

        # prepare input series
        batch_size, seq_len, n_channels = batch_x.shape
        batch_x = batch_x.permute(0,2,1).contiguous() # batch_size, n_channels, seq_len

        batch_x_flatten = batch_x.reshape(batch_size * n_channels, seq_len)

        return batch_x_flatten
    
    def _make_prediction(self, batch_x):
        
        batch_size, seq_len, n_channels = batch_x.shape

        batch_x_flatten_input = self._check_batch(batch_x)

        prediction = self.model.generate(batch_x_flatten_input, 
                                         max_new_tokens=self.pred_len, 
                                         num_samples=self.model_config["num_samples"])
        
        prediction = prediction.reshape(batch_size, n_channels, -1, self.pred_len)


        output = self._fetch_result(prediction, fcst_type=self.model_config["fcst_type"])

        
        return output


    def _predict_batch(self, batch_x, batch_x_mark, dec_inp, batch_y_mark):
        return self._make_prediction(batch_x)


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


    def _fetch_result(self, prediction, fcst_type='point'):
        """Fetch the forecasting result from ...models.tabpfn_time_series.tabpfn result. Point or Probalistic Forecasting."""

        # prediction in shape of (batch_size, n_channels, n_samples, pred_len)
        if fcst_type in ["point", "mean"]:

            output = torch.mean(prediction, dim=2)
            output = output.permute(0,2,1)

        elif fcst_type in ["median"]:
        
            output = torch.median(prediction, dim=2).values
            output = output.permute(0,2,1)

        elif fcst_type == ["prob", "probalistic"]:

            qcols = [prediction.quantile(q=q, dim=2).permute(0,2,1) for q in np.linspace(0.1,0.9,9)]
        else:
            raise ValueError(f"Currently not support {fcst_type} forecasting type. Only support point forecasting or probalistic forecasting, e.g., 'fcst_type' in ['median', 'point', 'prob', 'probalistic'].")

        return output

