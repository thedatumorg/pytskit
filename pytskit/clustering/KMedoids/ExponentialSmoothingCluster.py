import numpy as np
import time
import torch
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from pytskit.clustering.Cluster import Cluster
from scipy.spatial.distance import cdist

class ExponentialSmoothingCluster(Cluster):
    """
    Exponential Smoothing clustering algorithm implementation.
    
    This algorithm extracts features from time series using exponential smoothing,
    then applies K-Medoids clustering on these features.
    
    Parameters
    ----------
    n_clusters : int, optional (default=3)
        The number of clusters to create.
    max_iter : int, optional (default=300)
        The maximum number of iterations for K-Medoids.
    seasonal_periods : int, optional (default=4)
        The number of periods in a complete seasonal cycle.
    trend : str, optional (default='add')
        Type of trend component. Can be 'add' or 'mul'.
    seasonal : str, optional (default='add')
        Type of seasonal component. Can be 'add' or 'mul'.
    use_boxcox : bool, optional (default=False)
        Whether to use Box-Cox transformation.
    initialization_method : str, optional (default="heuristic")
        Method for initialization in exponential smoothing.
        
    Attributes
    ----------
    n_clusters : int
        The number of clusters.
    max_iter : int
        The maximum number of iterations.
    labels_ : ndarray
        Cluster labels for each data point.
    """
    
    def __init__(self, n_clusters=3, max_iter=300, seasonal_periods=4, trend='add', 
                 seasonal='add', use_boxcox=False, initialization_method="heuristic", 
                 output_directory=None, **kwargs):
        super().__init__(output_directory=output_directory)
        
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.seasonal_periods = seasonal_periods
        self.trend = trend
        self.seasonal = seasonal
        self.use_boxcox = use_boxcox
        self.initialization_method = initialization_method
        self.labels_ = None
        
    def fit(self, X):
        """
        Fit the Exponential Smoothing clustering model to the given data.
        
        Parameters
        ----------
        X : ndarray or torch.Tensor of shape (n_samples, n_timestamps) or (n_samples, 1, n_timestamps)
            The input time series data.
            
        Returns
        -------
        self : object
            Fitted estimator.
        """
        # Convert PyTorch tensor to numpy array
        if isinstance(X, torch.Tensor):
            X_np = X.cpu().numpy()
        else:
            X_np = X
            
        # Reshape X if needed
        if X_np.ndim == 3:
            X_np = X_np.reshape(X_np.shape[0], X_np.shape[-1])
        
        self.X_ = X_np
        
        # Apply exponential smoothing to extract features
        dist_time_start = time.time()
        
        coeff_features = np.zeros((X_np.shape[0], 3))
        for i, series in enumerate(X_np):
            # Ensure series is a 1D array
            if isinstance(series, np.ndarray) and series.ndim > 1:
                series = series.flatten()
                
            # Convert to pandas Series for ExponentialSmoothing
            import pandas as pd
            series_pd = pd.Series(series)
            
            try:
                fit1 = ExponentialSmoothing(
                    series_pd, 
                    seasonal_periods=self.seasonal_periods, 
                    trend=self.trend,
                    seasonal=self.seasonal, 
                    use_boxcox=self.use_boxcox, 
                    initialization_method=self.initialization_method
                ).fit()
                
                coeff_features[i, :] = np.nan_to_num(np.array([
                    fit1.params['smoothing_level'], 
                    fit1.params['smoothing_trend'], 
                    fit1.params['damping_trend']
                ]))
            except Exception as e:
                print(f"ExponentialSmoothing failed for series {i}: {e}")
                # Use zeros in case of failure
                coeff_features[i, :] = np.zeros(3)
        
        # Compute distance matrix
        dist_mat = cdist(coeff_features, coeff_features, metric='euclidean')
        dist_timing = time.time() - dist_time_start
        
        # Apply K-Medoids clustering
        cluster_time_start = time.time()
        self.labels_ = self._kmedoids_clustering(dist_mat)
        cluster_timing = time.time() - cluster_time_start
        
        # Store timing information
        self.dist_timing = dist_timing
        self.cluster_timing = cluster_timing
        
        return self
    
    def _kmedoids_clustering(self, distance_matrix):
        """
        Perform K-Medoids clustering based on the distance matrix.
        
        Parameters
        ----------
        distance_matrix : ndarray of shape (n_samples, n_samples)
            Pairwise distance matrix.
            
        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Cluster labels for each data point.
        """
        n_samples = distance_matrix.shape[0]
        
        # Initialize medoids randomly
        medoids = np.random.choice(n_samples, self.n_clusters, replace=False)
        
        for _ in range(self.max_iter):
            old_medoids = medoids.copy()
            
            # Assign each point to the nearest medoid
            labels = np.argmin(distance_matrix[:, medoids], axis=1)
            
            # Update medoids
            for i in range(self.n_clusters):
                cluster_indices = np.where(labels == i)[0]
                if len(cluster_indices) > 0:
                    # Find the point that minimizes the sum of distances to other points in the cluster
                    cluster_distances = distance_matrix[np.ix_(cluster_indices, cluster_indices)]
                    total_distances = cluster_distances.sum(axis=1)
                    min_index = np.argmin(total_distances)
                    medoids[i] = cluster_indices[min_index]
            
            # Check for convergence
            if np.array_equal(medoids, old_medoids):
                break
        
        # Final assignment
        labels = np.argmin(distance_matrix[:, medoids], axis=1)
        
        return labels
    
    def predict(self, X):
        """
        Predict the closest cluster each sample in X belongs to.
        
        Parameters
        ----------
        X : ndarray or torch.Tensor of shape (n_samples, n_timestamps) or (n_samples, 1, n_timestamps)
            New time series data to predict.
            
        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Index of the cluster each sample belongs to.
        """
        if not hasattr(self, 'labels_'):
            raise ValueError("Model has not been fitted yet.")
        
        # For new data, convert to numpy array
        if isinstance(X, torch.Tensor):
            X_np = X.cpu().numpy()
        else:
            X_np = X
            
        # For simplicity, call fit method and return results
        return self.fit(X_np).labels_
