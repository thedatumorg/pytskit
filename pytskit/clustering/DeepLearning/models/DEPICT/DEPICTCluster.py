from pytskit._not_included import require_model
from pytskit.clustering.DeepLearningCluster import DeepLearningCluster
import numpy as np
from .main import depict

class DEPICTCluster(DeepLearningCluster):
    """
    Deep clustering with DEPICT-style autoencoder + K-Means.

    This wrapper uses a convolutional / DEPICT-like autoencoder to
    learn latent representations for time series, then runs K-Means
    on the learned embeddings to obtain cluster assignments.

    Parameters
    ----------
    n_clusters : int, optional (default=8)
        Number of clusters for K-Means.
    """


    def __init__(self, n_clusters=8):
        require_model("DEPICT")
        super(DEPICTCluster, self).__init__()
        self.n_clusters = n_clusters

    def fit(self, X): 
        """
        Placeholder `fit` method for API compatibility.
        Parameters
        ----------
        X : array-like
            Input time series. Only the shape is printed; no training occurs.
        """
        pass

    def predict(self, X):
        """
        Predict cluster labels using DEPICT.

        Parameters
        ----------
        X : array-like
            Input time series data.

        Returns
        -------
        numpy.ndarray
            Cluster labels for each time series.
        """
        X = np.asarray(X)
        n_samples, _ = X.shape

        dummy_labels = np.zeros(n_samples)
        cluster_labels = depict(
            X, 
            dummy_labels, 
            self.n_clusters
        )

        return cluster_labels