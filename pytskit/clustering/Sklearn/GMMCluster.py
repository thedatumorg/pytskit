import numpy as np
from sklearn.mixture import GaussianMixture
from pytskit.clustering.Cluster import Cluster

class GMMCluster(Cluster):
    """
    Gaussian Mixture Model Clustering for data points, extending Cluster class.

    Parameters
    ----------
    n_clusters : int, default=None
        The number of clusters (same as n_components in GMM).
        If None, will be automatically set based on the number of unique labels in training data.
    covariance_type : {'full', 'tied', 'diag', 'spherical'}, default='full'
        The type of covariance parameters to use.
    max_iter : int, default=100
        The number of EM iterations to perform.
    random_state : int, default=None
        Controls the random seed for initialization.

    Attributes
    ----------
    model : GaussianMixture
        The fitted Gaussian Mixture Model.
    labels_ : numpy.ndarray
        The cluster labels for each point.
    """

    def __init__(self, n_clusters=8, covariance_type='full', max_iter=100, 
                 random_state=None, output_directory=None, **kwargs):
        super().__init__(output_directory=output_directory)
        self.n_clusters = n_clusters
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.random_state = random_state
        self.model = None

    def fit(self, X, y=None, **kwargs):
        """
        Fit the Gaussian Mixture Model to the data.

        Parameters
        ----------
        X : numpy.ndarray
            The input data array of shape (n_samples, n_features).
        y : numpy.ndarray, optional
            The labels for the data, used to determine the number of clusters if n_clusters is None.

        Returns
        -------
        self : object
            Returns self.
        """
        if self.n_clusters is None and y is not None:
            self.n_clusters = len(np.unique(y))
            print(f"Automatically setting n_clusters to {self.n_clusters} based on unique labels")

        # Reshape the input if it's 3D (time series data)
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)

        self.model = GaussianMixture(
            n_components=self.n_clusters,
            covariance_type=self.covariance_type,
            max_iter=self.max_iter,
            random_state=self.random_state
        )
        
        print(f"Using n_components = {self.n_clusters} for GMM clustering")
        
        self.model.fit(X)
        return self

    def predict(self, X):
        """
        Predict the cluster labels for the data.

        Parameters
        ----------
        X : numpy.ndarray
            The input data array of shape (n_samples, n_features) or (n_samples, n_timesteps, n_features).

        Returns
        -------
        numpy.ndarray
            Predicted cluster labels.
        """
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)
        return self.model.predict(X) 