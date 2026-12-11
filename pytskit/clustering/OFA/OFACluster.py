from pytskit._not_included import require_model
from pytskit.clustering.Cluster import Cluster
import numpy as np
import torch
from .main import ofa

class OFACluster(Cluster):
    """
    Clustering wrapper for OFA (One Fits All).

    This class provides a simple interface for applying the OFA clustering
    algorithm to vector-based time series representations.

    Parameters
    ----------
    n_clusters : int, optional (default=8)
        Number of clusters to form.
    """

    def __init__(self, n_clusters=8):
        require_model("One-Fits-All (GPT4TS)")
        self.n_clusters = n_clusters
    def fit(self, X):
        """
        Placeholder fit method for API compatibility.

        Parameters
        ----------
        X : numpy.ndarray
            Input data. No training is performed for OFA.

        Returns
        -------
        self : OFACluster
        """
        pass

    def predict(self, X):
        """
        Predict clustering labels using OFA.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features)
            The flattened input data array.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Cluster labels for each sample.
        """
        X = np.asarray(X)
        n_samples, _ = X.shape

        dummy_labels = np.zeros(n_samples)
        cluster_labels = ofa(X, dummy_labels, self.n_clusters)
        return cluster_labels
