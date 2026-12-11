"""
This function is adapted from [timesfm] by [siriuz42 et al.]
Original source: [https://github.com/google-research/timesfm]
"""
import numpy as np

from pytskit.anomaly_detection.models.base import BaseDetector
from pytskit.anomaly_detection.models.timesfm.base import TimesFmHparams, TimesFmCheckpoint
from pytskit.anomaly_detection.models.timesfm.timesfm_torch import TimesFmTorch as TimesFm

class TimesFM(BaseDetector):
    """
    TimesFM-based anomaly detector using reconstruction-style forecasting errors.

    This detector wraps the pretrained **TimesFM** foundation model and uses
    its 1-step or multi-step forecast error as the anomaly score. For each
    channel, it:

    1. Slices the univariate series into overlapping windows of length
       ``win_size`` plus ``prediction_length`` via :meth:`create_dataset`.
    2. Uses TimesFM to predict the next ``prediction_length`` values given
       the past ``win_size`` timesteps.
    3. Computes per-timestep squared error between the ground truth target
       window and the TimesFM forecasts.
    4. Averages anomaly scores across all channels (if ``input_c > 1``).
    5. Pads window-level scores back to point-wise scores aligned with the
       original time index.

    Parameters
    ----------
    win_size : int, default=96
        Length of the historical context window used as input to TimesFM.

    prediction_length : int, default=1
        Number of future steps to forecast. Also used as the size of the
        target segment for anomaly scoring.

    input_c : int, default=1
        Number of feature channels in the raw time series. The detector
        runs TimesFM independently on each channel and averages the MSE
        anomaly scores across channels.

    Attributes
    ----------
    model_name : str
        Name identifier for this detector (``"TimesFM"``).

    win_size : int
        Historical window length passed to :meth:`create_dataset`.

    prediction_length : int
        Forecast horizon for TimesFM and size of the supervised target.

    input_c : int
        Number of channels in the input time series.

    score_list : list[np.ndarray]
        List of channel-wise anomaly score arrays produced during
        :meth:`fit`. Shape per entry: ``(n_windows,)``.

    decision_scores_ : np.ndarray
        Point-wise anomaly scores of shape ``(T,)`` after padding/aligning
        the window-level scores produced by TimesFM.
    """

    def __init__(self, 
                 win_size=96, 
                 prediction_length=1, 
                 input_c=1):

        self.model_name = 'TimesFM'
        self.win_size = win_size
        self.prediction_length = prediction_length
        self.input_c = input_c
        self.score_list = []

    def fit(self, data):
        """
        Fit the TimesFM-based anomaly detector on a multivariate time series.

        This method does **not** train TimesFM (it is a frozen, pretrained
        model). Instead, it:

        1. Applies a sliding window to each channel independently to form
           (history, target) pairs using :meth:`create_dataset`.
        2. Runs TimesFM forecasting on each history window.
        3. Uses the MSE between TimesFM forecasts and the ground truth
           target window as the anomaly score for that window.
        4. Averages channel-wise scores if ``input_c > 1``.
        5. Pads the window-level scores back to a point-wise series of
           length ``len(data)``.

        Parameters
        ----------
        data : np.ndarray of shape (T, input_c)
            Input multivariate time series. The second dimension must
            match ``input_c``.

        Returns
        -------
        self : TimesFM
            Fitted detector with ``decision_scores_`` populated.
        """

        for channel in range(self.input_c):
            
            data_channel = data[:, channel].reshape(-1, 1)
            data_win, data_target = self.create_dataset(data_channel, slidingWindow=self.win_size, predict_time_steps=self.prediction_length)
            # print('data_win: ', data_win.shape)         # (2330, 100)
            # print('data_target: ', data_target.shape)   # (2330, 1)

            tfm = TimesFm(
                hparams=TimesFmHparams(
                    backend="gpu",
                    per_core_batch_size=32,
                    horizon_len=self.prediction_length,
                ),
                checkpoint=TimesFmCheckpoint(
                    huggingface_repo_id="google/timesfm-1.0-200m-pytorch"),
            )

            forecast_input = [data_win[i, :] for i in range(data_win.shape[0])]
            point_forecast, _ = tfm.forecast(forecast_input)

            print('predictions: ', point_forecast.shape)

            ### using mse as the anomaly score
            scores = (data_target.squeeze() - point_forecast.squeeze()) ** 2
            # scores = np.mean(scores, axis=1)
            self.score_list.append(scores)

        scores_merge = np.mean(np.array(self.score_list), axis=0)
        # print('scores_merge: ', scores_merge.shape)

        padded_decision_scores = np.zeros(len(data))
        padded_decision_scores[: self.win_size+self.prediction_length-1] = scores_merge[0]
        padded_decision_scores[self.win_size+self.prediction_length-1 : ]=scores_merge

        self.decision_scores_ = padded_decision_scores


    def decision_function(self, X):
        """
        Not used, present for API consistency by convention.
        """        
        pass

    def create_dataset(self, X, slidingWindow, predict_time_steps=1):
        Xs, ys = [], []
        for i in range(len(X) - slidingWindow - predict_time_steps+1):
            
            tmp = X[i : i + slidingWindow + predict_time_steps].ravel()
            # tmp= MinMaxScaler(feature_range=(0,1)).fit_transform(tmp.reshape(-1,1)).ravel()
            
            x = tmp[:slidingWindow]
            y = tmp[slidingWindow:]
            Xs.append(x)
            ys.append(y)
        return np.array(Xs), np.array(ys)