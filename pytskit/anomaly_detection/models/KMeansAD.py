"""
This function is adapted from [TimeEval-algorithms] by [CodeLionX&wenig]
Original source: [https://github.com/TimeEval/TimeEval-algorithms]
"""

from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.cluster import KMeans
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from ..utils.utility import zscore

class KMeansAD(BaseEstimator, OutlierMixin):
    """K-means based sliding-window anomaly detector for time series.

    This detector converts a univariate or multivariate time series into
    overlapping window embeddings, optionally z-score normalizes each window,
    fits a KMeans clustering model in the resulting feature space, and uses
    the distance to the assigned centroid as an anomaly score. Window-level
    scores are then projected back to point-wise scores by averaging over
    all windows that cover each timestamp.

    Parameters
    ----------
    k : int
        Number of clusters (K) used by the internal KMeans model.

    window_size : int
        Length of each sliding window (in time steps).

    stride : int
        Stride between consecutive windows. A stride of 1 yields
        maximally overlapping windows.

    n_jobs : int, optional (default=1)
        Placeholder for compatibility with scikit-learn estimators.
        Currently unused; KMeans is initialized without the `n_jobs`
        parameter.

    normalize : bool, optional (default=True)
        If True, each window is z-score normalized along the feature
        dimension before clustering. If False, raw window values are
        used.

    Attributes
    ----------
    model : sklearn.cluster.KMeans
        The underlying KMeans instance used to cluster window
        embeddings.

    padding_length : int
        Number of trailing time steps that are effectively padded when
        mapping window-level scores back to point-wise scores. This is
        determined from the series length, window size, and stride.

    """
    def __init__(self, k, window_size, stride, n_jobs=1, normalize=True):
        self.k = k
        self.window_size = window_size
        self.stride = stride
        self.model = KMeans(n_clusters=k)
        self.padding_length = 0
        self.normalize = normalize

    def _preprocess_data(self, X: np.ndarray) -> np.ndarray:
        flat_shape = (X.shape[0] - (self.window_size - 1), -1)  # in case we have a multivariate TS
        slides = sliding_window_view(X, window_shape=self.window_size, axis=0).reshape(flat_shape)[::self.stride, :]
        self.padding_length = X.shape[0] - (slides.shape[0] * self.stride + self.window_size - self.stride)
        print(f"Required padding_length={self.padding_length}")
        if self.normalize: slides = zscore(slides, axis=1, ddof=1)
        return slides

    def _custom_reverse_windowing(self, scores: np.ndarray) -> np.ndarray:
        print("Reversing window-based scores to point-based scores:")
        print(f"Before reverse-windowing: scores.shape={scores.shape}")
        # compute begin and end indices of windows
        begins = np.array([i * self.stride for i in range(scores.shape[0])])
        ends = begins + self.window_size

        # prepare target array
        unwindowed_length = self.stride * (scores.shape[0] - 1) + self.window_size + self.padding_length
        mapped = np.full(unwindowed_length, fill_value=np.nan)

        # only iterate over window intersections
        indices = np.unique(np.r_[begins, ends])
        for i, j in zip(indices[:-1], indices[1:]):
            window_indices = np.flatnonzero((begins <= i) & (j-1 < ends))
            # print(i, j, window_indices)
            mapped[i:j] = np.nanmean(scores[window_indices])

        # replace untouched indices with 0 (especially for the padding at the end)
        np.nan_to_num(mapped, copy=False)
        print(f"After reverse-windowing: scores.shape={mapped.shape}")
        return mapped

    def fit(self, X: np.ndarray, y=None, preprocess=True) -> 'KMeansAD':
        """Fit the KMeans model on sliding-window embeddings.

        Parameters
        ----------
        X : np.ndarray
            Input time series. If ``preprocess=True``, it is converted
            to a window matrix via :meth:`_preprocess_data`. Otherwise,
            ``X`` is assumed to already be in window-embedded form.

        y : Ignored
            Present for API compatibility with scikit-learn estimators.

        preprocess : bool, optional (default=True)
            If True, run the internal preprocessing pipeline to build
            window embeddings before fitting. If False, treat ``X`` as
            precomputed features.

        Returns
        -------
        self : KMeansAD
            Fitted estimator.
        """
        if preprocess:
            X = self._preprocess_data(X)
        self.model.fit(X)
        return self

    def predict(self, X: np.ndarray, preprocess=True) -> np.ndarray:
        """Compute point-wise anomaly scores for a time series.

        For each window, the distance to its assigned centroid is used
        as an anomaly score. These window-level scores are then mapped
        back to time indices using :meth:`_custom_reverse_windowing`.

        Parameters
        ----------
        X : np.ndarray
            Input time series or precomputed window matrix, depending
            on ``preprocess``.

        preprocess : bool, optional (default=True)
            If True, convert the raw series into window embeddings with
            :meth:`_preprocess_data`. If False, treat ``X`` as already
            window-embedded.

        Returns
        -------
        scores : np.ndarray, shape (T_out,)
            Point-wise anomaly scores, where larger values indicate
            higher deviation from the learned cluster structure.
        """
        if preprocess:
            X = self._preprocess_data(X)
        clusters = self.model.predict(X)
        diffs = np.linalg.norm(X - self.model.cluster_centers_[clusters], axis=1)
        return self._custom_reverse_windowing(diffs)

    def fit_predict(self, X, y=None) -> np.ndarray:
        """Fit the detector and return point-wise anomaly scores.

        Convenience wrapper for :meth:`fit` followed by :meth:`predict`
        using a shared preprocessing pass.

        Parameters
        ----------
        X : np.ndarray
            Input time series to fit on and score.

        y : Ignored
            Present for API compatibility.

        Returns
        -------
        scores : np.ndarray, shape (T_out,)
            Point-wise anomaly scores after fitting on ``X``.
        """
        X = self._preprocess_data(X)
        self.fit(X, y, preprocess=False)
        return self.predict(X, preprocess=False)
