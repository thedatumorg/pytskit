import numpy as np
from sklearn.cluster import Birch
from pytskit.clustering.Cluster import Cluster

class BirchCluster(Cluster):
    """
    Birch Clustering for data points, extending Cluster class.

    Parameters
    ----------
    n_clusters : int, default=None
        The number of clusters.
    threshold : float, default=0.5
        The threshold for the radius of the subclusters obtained by merging a new sample and the closest subcluster.
    branching_factor : int, default=50
        Maximum number of CF subclusters in each node.

    Attributes
    ----------
    model : Birch
        The fitted Birch model.
    labels_ : numpy.ndarray
        The cluster labels for each point.
    """

    def __init__(self, n_clusters=None, threshold=0.5, branching_factor=50, output_directory=None, **kwargs):
        super().__init__(output_directory=output_directory)
        self.n_clusters = n_clusters
        self.threshold = threshold
        self.branching_factor = branching_factor
        self.model = None

    def fit(self, X, y=None, **kwargs):
        """
        Fit the Birch model to the data.

        Parameters
        ----------
        X : numpy.ndarray
            The input data array of shape (n_samples, n_features) or (n_samples, n_timesteps, n_features).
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

        if len(X.shape) == 3:
            print(f"Reshaping 3D input data from {X.shape} to 2D")
            X = X.reshape(X.shape[0], -1)
            print(f"Reshaped data shape: {X.shape}")

        self.model = Birch(
            n_clusters=self.n_clusters,
            threshold=self.threshold,
            branching_factor=self.branching_factor
        )
        
        print(f"Using Birch with threshold={self.threshold}, branching_factor={self.branching_factor}")
        print(f"Number of clusters: {self.n_clusters}")
        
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