from pytskit._not_included import require_model
from pytskit.clustering.Cluster import Cluster
import numpy as np
from .RunManyClusters_Fast import UShapelet


class UShapeletCluster(Cluster):
    """
    Unsupervised Shapelet-based clustering (U-Shapelet).

    This class provides a wrapper around a U-Shapelet-based clustering routine.
    Unlike centroid-based algorithms (e.g., K-Means), U-Shapelet discovers
    discriminative subsequences ("shapelets") in the time series and uses them
    to assign cluster memberships.

    Parameters
    ----------
    n_clusters : int, optional (default=8)
        Desired number of clusters. This is stored for config/logging, and may
        or may not be used internally by the underlying U-Shapelet
        implementation depending on how :func:`UShapelet` is defined.
    """
    def __init__(self, n_clusters=8):
        require_model("U-Shapelet")
        self.n_clusters = n_clusters        

    def fit(self, X):
        """
        Fit the U-Shapelet clustering model.

        Parameters
        ----------
        X : array-like
            Input data to fit on. Expected shape is implementation-dependent
            but commonly:
            - (n_samples, series_length), or
            - (n_samples, n_channels, series_length).

        Returns
        -------
        self : UShapeletCluster
            Returns the instance itself. Currently a no-op that exists for API
            consistency with other clustering classes.
        """
        pass

    def predict(self, X):
        """
        Predict cluster labels for the data using U-Shapelet.

        Parameters
        ----------
        X : array-like
            Input time series data. Expected shape should match the requirement
            of :func:`UShapelet`, e.g.:
            - (n_samples, series_length), or
            - (n_samples, n_channels, series_length).

        Returns
        -------
        np.ndarray of shape (n_samples,)
            Integer cluster labels for each sample, as returned by
            :func:`UShapelet`.
        """
        predictions = UShapelet(X)
        return predictions
