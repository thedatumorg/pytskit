from pytskit.clustering.DeepLearningCluster import DeepLearningCluster
import numpy as np
import torch
from .main import sdcn

class SDCNCluster(DeepLearningCluster):
    """
    SDCN-based clustering classifier extending Cluster. This class implements the Structural Deep Clustering Network (SDCN) for 
    unsupervised clustering of time series data, combining deep autoencoders 
    with graph neural networks.
    
    Parameters
    ----------
    n_clusters : int, optional
        Number of clusters to form. Default is 8.
    """

    def __init__(self, n_clusters=8):
        super(SDCNCluster, self).__init__()
        self.n_clusters = n_clusters
    def fit(self, X):
        """
        Fit the SDCN clustering model to the data without labels.

        Parameters
        ----------
        X : numpy.ndarray
            The input data array of shape (n_samples, n_features).
        """       
        pass

    def predict(self, X):
        """
        Predict clustering labels for the data.

        Parameters
        ----------
        X : numpy.ndarray
            The input data array of shape (n_samples, n_features).

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Cluster labels for each data point.
        """
        X = np.asarray(X)
        n_samples, _ = X.shape

        dummy_labels = np.zeros(n_samples)
        cluster_labels = sdcn(X, dummy_labels, self.n_clusters)
        return cluster_labels