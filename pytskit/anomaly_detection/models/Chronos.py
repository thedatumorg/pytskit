"""
This class is adapted from [chronos-forecasting] by [lostella et al.]
Original source: https://github.com/amazon-science/chronos-forecasting

Chronos-based anomaly detector using Chronos2Pipeline.
"""

import numpy as np
import torch

from .base import BaseDetector
from ..utils.torch_utility import get_gpu
from pytskit.anomaly_detection.models.chronos.chronos2 import Chronos2Pipeline


class ChronosAD(BaseDetector):
    """
    Chronos-based anomaly detector.

    Parameters
    ----------
    win_size : int
        Length of historical context window used for forecasting.
    prediction_length : int
        Horizon to predict; anomaly score is based on forecast error over this horizon.
    input_c : int
        Number of channels (features) in the input time series.
    batch_size : int
        Batch size for Chronos inference (number of windows per batch).
    pretrained_model_name_or_path : str
        HF model name or local path for Chronos-2.
    use_cuda : bool
        Whether to use GPU if available.
    """
    def __init__(
        self,
        win_size: int = 100,
        prediction_length: int = 1,
        input_c: int = 1,
        batch_size: int = 64,
        pretrained_model_name_or_path: str = "amazon/chronos-2",
        use_cuda: bool = True,
    ):
        self.model_name = "Chronos2"
        self.win_size = win_size
        self.prediction_length = prediction_length
        self.input_c = input_c
        self.batch_size = batch_size
        self.device = get_gpu(use_cuda)
        self.score_list = []

        # load Chronos-2 pipeline
        self.pipeline = Chronos2Pipeline.from_pretrained(pretrained_model_name_or_path)
        self.pipeline.model.to(self.device)
        self.pipeline.model.eval()

    def _create_dataset(self, X: np.ndarray, slidingWindow: int, predict_time_steps: int = 1):
        """
        Create dataset for time series forecasting.

        Parameters
        ----------
        X : np.ndarray
            Shape (T, 1) for a single channel.
        slidingWindow : int
            Context window length.
        predict_time_steps : int
            Forecast horizon.

        Returns
        -------
        Xs : np.ndarray
            Shape (num_windows, slidingWindow)
        ys : np.ndarray
            Shape (num_windows, predict_time_steps)
        """
        Xs, ys = [], []
        T = len(X)
        for i in range(T - slidingWindow - predict_time_steps + 1):
            tmp = X[i : i + slidingWindow + predict_time_steps].ravel()
            x = tmp[:slidingWindow]
            y = tmp[slidingWindow:]
            Xs.append(x)
            ys.append(y)
        return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)

    def _compute_scores_for_data(self, data: np.ndarray) -> np.ndarray:
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        else:
            data = np.asarray(data)
        T = data.shape[0]

        self.score_list = []

        # per-channel forecasting error
        for channel in range(self.input_c):
            # shape (T, 1)
            data_channel = data[:, channel].reshape(-1, 1)
            Xs, ys = self._create_dataset(
                data_channel,
                slidingWindow=self.win_size,
                predict_time_steps=self.prediction_length,
            )

            # shape (B, C, L)
            inputs = Xs.reshape(-1, 1, self.win_size)

            # use quantile forecasts and mean (median)
            with torch.no_grad():
                _, mean_list = self.pipeline.predict_quantiles(
                    inputs=inputs,
                    prediction_length=self.prediction_length,
                    quantile_levels=[0.1, 0.5, 0.9],
                    batch_size=self.batch_size,
                    limit_prediction_length=False,
                )

            preds = np.stack(
                [m.squeeze(0).cpu().numpy() for m in mean_list], axis=0
            )

            # MSE over the forecast horizon (one score per window)
            targets = ys
            sq_err = (targets - preds) ** 2
            scores = sq_err.mean(axis=-1)
            self.score_list.append(scores)
        
        # merge across channels by averaging
        scores_merge = np.mean(np.stack(self.score_list, axis=0), axis=0)
        padded_decision_scores = np.zeros(T, dtype=np.float32)
        offset = self.win_size + self.prediction_length - 1
        padded_decision_scores[:offset] = scores_merge[0]
        padded_decision_scores[offset:] = scores_merge

        return padded_decision_scores


    def zero_shot(self, data):
        self.decision_scores_ = self._compute_scores_for_data(data)

    def fit(self, data):
        self.decision_scores_ = self._compute_scores_for_data(data)
        return self

    def decision_function(self, data):
        """
        Compute anomaly scores for new data using the current Chronos-2 model.

        Parameters
        ----------
        data : array-like, shape (T, input_c)

        Returns
        -------
        scores : np.ndarray, shape (T,)
            Anomaly scores aligned to the original time index.
        """
        return self._compute_scores_for_data(data)
