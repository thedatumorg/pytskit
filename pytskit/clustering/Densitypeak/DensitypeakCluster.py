from pytskit._not_included import require_model
import numpy as np
from pytskit.clustering.Cluster import Cluster
from pytskit.clustering.Densitypeak.densitypeaks import DensityPeakCluster

class DensitypeakCluster(Cluster):
    """
    Density Peak Clustering algorithm wrapped as a Cluster class.
    
    Parameters
    ----------
    n_clusters : int, optional (default=None)
        Number of clusters to form. If provided, will override the automatic threshold detection.
    dc : float or str, optional (default=None)
        The local density threshold. Use None for default select, 'auto' for auto select.
    gauss_cutoff : bool, optional (default=True)
        The neighbor cutoff function. True for Gaussian, False for hard cutoff.
    threshold_metric : str, optional (default='median')
        The metric used to determine the density and distance thresholds.
        Options: 'median' or 'kneepoint'. If 'kneepoint' is used and kneed library is not available,
        a simplified knee point detection will be used.
    density_threshold : float, optional (default=None)
        The density threshold to filter center. Use None for auto.
    distance_threshold : float, optional (default=None)
        The distance threshold to filter center. Use None for auto.
    anormal : bool, optional (default=True)
        Whether to assign anormal points to -1.
    """
    
    def __init__(self, 
                 n_clusters=None, 
                 dc=None, 
                 gauss_cutoff=True, 
                 threshold_metric='median',
                 density_threshold=None, 
                 distance_threshold=None, 
                 anormal=True,
                 output_directory=None, 
                 **kwargs):
        require_model("Density Peaks")
        
        super().__init__(output_directory=output_directory)
        
        # Save parameters
        self.n_clusters = kwargs.get('n_clusters', n_clusters)
        self.dc = dc
        self.gauss_cutoff = gauss_cutoff
        self.threshold_metric = threshold_metric
        self.density_threshold = density_threshold
        self.distance_threshold = distance_threshold
        self.anormal = anormal
        
        # Initialize the DensityPeakCluster algorithm
        self.model = DensityPeakCluster(
            dc=self.dc,
            silence=True,
            gauss_cutoff=self.gauss_cutoff,
            threshold_metric=self.threshold_metric,
            density_threshold=self.density_threshold,
            distance_threshold=self.distance_threshold,
            anormal=self.anormal,
            n_clusters=self.n_clusters
        )
        
        self.labels_ = None
        self.X_train_ = None  # Store training data for predict
        self.original_shape_ = None  # Store original shape of input data
    
    def fit(self, X, y=None):
        """
        Fit the model to the data.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples, n_timesteps, n_features)
            Training data.
        y : None
            Not used, present for API consistency.
            
        Returns
        -------
        self : object
            Returns self.
        """
        # Convert to numpy array if needed
        if not isinstance(X, np.ndarray):
            X = np.array(X)
        
        # Store original shape for prediction
        self.original_shape_ = X.shape
            
        # Handle 3D time series data by reshaping to 2D
        if X.ndim == 3:
            n_samples, n_timesteps, n_features = X.shape
            X_reshaped = X.reshape(n_samples, n_timesteps * n_features)
        else:
            X_reshaped = X
            
        # Store training data for prediction
        self.X_train_ = X_reshaped
        
        # Calculate distance matrix
        from scipy.spatial.distance import pdist, squareform
        dist_matrix = squareform(pdist(X_reshaped, metric='euclidean'))
        
        # Fit the model
        self.model.data = dist_matrix
        self.model.n_id = dist_matrix.shape[0]
        
        # Set the n_clusters parameter again in case it was updated since initialization
        self.model.n_clusters = self.n_clusters
        
        self.labels_ = self.model.fit(dist_matrix)
        
        return self
    
    def predict(self, X):
        """
        Predict the closest cluster each sample in X belongs to.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples, n_timesteps, n_features)
            New data to predict.
            
        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Index of the cluster each sample belongs to.
        """
        if self.labels_ is None or self.X_train_ is None:
            raise ValueError("Model must be fitted before making predictions")
        
        # Convert to numpy array if needed
        if not isinstance(X, np.ndarray):
            X = np.array(X)
            
        # Handle 3D time series data by reshaping to 2D, keeping consistent with fit
        if X.ndim == 3:
            n_samples, n_timesteps, n_features = X.shape
            if self.original_shape_[1:] != (n_timesteps, n_features):
                raise ValueError(f"Shape of X incompatible with the model. "
                                f"Expected {self.original_shape_[1:]}, got {(n_timesteps, n_features)}")
            X_reshaped = X.reshape(n_samples, n_timesteps * n_features)
        else:
            if self.original_shape_[1] != X.shape[1]:
                raise ValueError(f"Shape of X incompatible with the model. "
                                f"Expected {self.original_shape_[1]} features, got {X.shape[1]}")
            X_reshaped = X
        
        # Method 1: Assign each new point to the cluster of its nearest neighbor in training data
        from scipy.spatial.distance import cdist
        
        # Compute distances to all training points
        distances = cdist(X_reshaped, self.X_train_, metric='euclidean')
        
        # Find the index of the closest training point for each test point
        closest_indices = np.argmin(distances, axis=1)
        
        # Assign the same cluster as the closest training point
        return self.labels_[closest_indices]
