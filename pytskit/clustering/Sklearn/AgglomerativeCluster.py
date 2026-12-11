import numpy as np
from sklearn.cluster import AgglomerativeClustering
from pytskit.clustering.Cluster import Cluster

class AgglomerativeCluster(Cluster):
    """
    Agglomerative Clustering for data points, extending Cluster class.

    Parameters
    ----------
    n_clusters : int, default=None
        The number of clusters.
        If None, will be automatically set based on the number of unique labels in training data.
    linkage : str, default='ward'
        The linkage criterion determines which distance to use between sets of observations.
        Valid values: 'ward', 'complete', 'average', 'single'.
    distance_threshold : float, default=None
        The linkage distance threshold above which clusters will not be merged.
        If None, no threshold is applied.

    Attributes
    ----------
    model : AgglomerativeClustering
        The fitted Agglomerative Clustering model.
    labels_ : numpy.ndarray
        The cluster labels for each point.
    """

    def __init__(self, n_clusters=8, linkage='ward', 
                 distance_threshold=None, output_directory=None, **kwargs):
        super().__init__(output_directory=output_directory)
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.distance_threshold = distance_threshold
        self.model = None

    def fit(self, X, y=None, **kwargs):
        """
        Fit the Agglomerative Clustering model to the data.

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
        # 如果n_clusters为None且y不为None，则使用标签数量作为n_clusters
        if self.n_clusters is None and y is not None:
            self.n_clusters = len(np.unique(y))
            print(f"Automatically setting n_clusters to {self.n_clusters} based on unique labels")

        # Reshape the input if it's 3D (time series data)
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)

        # If both n_clusters and distance_threshold are None, we need at least one of them
        if self.n_clusters is None and self.distance_threshold is None:
            raise ValueError("Either n_clusters or distance_threshold must be specified")

        # Create the model with appropriate parameters
        model_params = {
            'n_clusters': self.n_clusters,
            'linkage': self.linkage
        }
        
        # Only add distance_threshold if it's not None
        if self.distance_threshold is not None:
            model_params['distance_threshold'] = self.distance_threshold
            
            # If distance_threshold is provided, n_clusters must be None
            if self.n_clusters is not None:
                print("Warning: Both n_clusters and distance_threshold are provided. Setting n_clusters to None.")
                model_params['n_clusters'] = None

        self.model = AgglomerativeClustering(**model_params)
        
        print(f"Using AgglomerativeClustering with linkage={self.linkage}")
        if self.n_clusters:
            print(f"Number of clusters: {self.n_clusters}")
        if self.distance_threshold:
            print(f"Distance threshold: {self.distance_threshold}")
        
        self.model.fit(X)
        return self

    def predict(self, X):
        """
        Predict the cluster labels for the data.
        Note: AgglomerativeClustering does not have a predict method in sklearn,
        so we need to fit the model again on the combined data and return the labels
        for the new samples.

        Parameters
        ----------
        X : numpy.ndarray
            The input data array of shape (n_samples, n_features) or (n_samples, n_timesteps, n_features).

        Returns
        -------
        numpy.ndarray
            Predicted cluster labels.
        """
        if self.model is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
            
        # Reshape the input if it's 3D (time series data)
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)
            
        # For AgglomerativeClustering, we need to fit the model again
        # This is a limitation of sklearn's implementation
        if hasattr(self.model, 'predict'):
            # If model has predict method (future sklearn versions might add it)
            return self.model.predict(X)
        else:
            # Otherwise, we have to fit again on the new data
            # This is not ideal but necessary given sklearn's limitations
            # Create a new model with the same parameters
            model_params = {
                'n_clusters': self.n_clusters,
                'linkage': self.linkage
            }
            
            if hasattr(self.model, 'distance_threshold') and self.model.distance_threshold is not None:
                model_params['distance_threshold'] = self.model.distance_threshold
            
            new_model = AgglomerativeClustering(**model_params)
            new_model.fit(X)
            return new_model.labels_
