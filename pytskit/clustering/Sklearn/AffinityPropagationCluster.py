import numpy as np
from sklearn.cluster import AffinityPropagation
from pytskit.clustering.Cluster import Cluster

class AffinityPropagationCluster(Cluster):
    """
    Affinity Propagation Clustering for data points, extending Cluster class.

    Parameters
    ----------
    damping : float, default=0.5
        Damping factor between 0.5 and 1.
    max_iter : int, default=200
        Maximum number of iterations.
    random_state : int, default=None
        Controls the random seed for initialization.

    Attributes
    ----------
    model : AffinityPropagation
        The fitted Affinity Propagation model.
    labels_ : numpy.ndarray
        The cluster labels for each point.
    """

    def __init__(self, damping=0.5, max_iter=200, random_state=None, output_directory=None, **kwargs):
        super().__init__(output_directory=output_directory)
        self.damping = damping
        self.max_iter = max_iter
        self.random_state = random_state
        self.model = None

    def fit(self, X, y=None, **kwargs):
        """
        Fit the Affinity Propagation model to the data.

        Parameters
        ----------
        X : numpy.ndarray
            The input data array of shape (n_samples, n_features).
        y : numpy.ndarray, optional
            Target labels (not used in Affinity Propagation but included for compatibility).

        Returns
        -------
        self : object
            Returns self.
        """
        self.model = AffinityPropagation(
            damping=self.damping,
            max_iter=self.max_iter,
            random_state=self.random_state
        )
        
        self.model.fit(X)
        return self

    def predict(self, X):
        """
        Predict the cluster labels for the data.

        Parameters
        ----------
        X : numpy.ndarray
            The input data array of shape (n_samples, n_features).

        Returns
        -------
        numpy.ndarray
            Predicted cluster labels.
        """
        return self.model.predict(X) 