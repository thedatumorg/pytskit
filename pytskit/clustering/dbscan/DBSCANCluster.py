from pytskit.clustering.Cluster import Cluster
from sklearn.cluster import DBSCAN
import numpy as np
import time
import os
import torch
from scipy.spatial.distance import cdist

class DBSCANCluster(Cluster):
    """
    DBSCAN clustering algorithm implementation.
    
    This class is a wrapper around sklearn's DBSCAN implementation,
    with additional support for precomputed distance matrices.
    
    Parameters
    ----------
    eps : float, optional (default=0.5)
        The maximum distance between two samples for them to be considered as in the same neighborhood.
    min_samples : int, optional (default=5)
        The number of samples in a neighborhood for a point to be considered as a core point.
    metric : string or callable, optional (default='euclidean')
        The metric to use when calculating distance between instances in a feature array.
        If 'precomputed', a precomputed distance matrix is expected.
    precomputed : str, optional (default='False')
        Whether to use a precomputed distance matrix. 'True' or 'False'.
    precomputed_dist_path : str, optional (default=None)
        Path to the directory containing precomputed distance matrices.
    distance_measure : str, optional (default='euclidean')
        The distance measure to use when computing distance matrix (if not precomputed).
    algorithm : {'auto', 'ball_tree', 'kd_tree', 'brute'}, optional (default='auto')
        The algorithm to be used by the NearestNeighbors module.
    leaf_size : int, optional (default=30)
        Leaf size passed to BallTree or KDTree.
    n_jobs : int or None, optional (default=None)
        The number of parallel jobs to run for neighbors search.
    output_directory : str, optional (default=None)
        Directory to save output files.
    
    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster labels for each point in the dataset. Noisy samples are given the label -1.
    """
    
    def __init__(self, 
                 eps=0.5, 
                 min_samples=5, 
                 metric='euclidean', 
                 p=2, 
                 algorithm='auto', 
                 leaf_size=30, 
                 n_jobs=None,
                 precomputed='False',
                 precomputed_dist_path=None,
                 distance_measure='euclidean',
                 output_directory=None,
                 **kwargs):
        
        super().__init__(output_directory=output_directory)
        
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.p = p
        self.algorithm = algorithm
        self.leaf_size = leaf_size
        self.n_jobs = n_jobs
        self.precomputed = precomputed
        self.precomputed_dist_path = precomputed_dist_path
        self.distance_measure = distance_measure
        self.labels_ = None
        self.dist_timing = None
        self.cluster_timing = None
        
        # Create DBSCAN model with appropriate parameters
        if self.metric == 'precomputed' or self.precomputed == 'True':
            self.model = DBSCAN(
                eps=self.eps,
                min_samples=self.min_samples,
                metric='precomputed',
                algorithm=self.algorithm,
                leaf_size=self.leaf_size,
                n_jobs=self.n_jobs
            )
        else:
            self.model = DBSCAN(
                eps=self.eps,
                min_samples=self.min_samples,
                metric=self.metric,
                p=self.p,
                algorithm=self.algorithm,
                leaf_size=self.leaf_size,
                n_jobs=self.n_jobs
            )

    def fit(self, X):
        """
        Fit the DBSCAN clustering model to the data.
        
        Parameters
        ----------
        X : array-like or torch.Tensor of shape (n_samples, n_features) or (n_samples, n_samples)
            The input data. If X has shape (n_samples, n_samples) and metric='precomputed',
            X is interpreted as a precomputed distance matrix.
            
        Returns
        -------
        self : object
            Returns self.
        """
        # Convert PyTorch tensor to numpy array
        if isinstance(X, torch.Tensor):
            X_np = X.cpu().numpy()
        else:
            X_np = X
            
        # Reshape X if needed
        if X_np.ndim == 3:
            X_np = X_np.reshape(X_np.shape[0], -1)
        
        self.X_ = X_np
        
        if self.precomputed == 'True':
            # Use precomputed distance matrix
            try:
                dist_time_start = time.time()
                dist_mat = np.loadtxt(os.path.join(
                    self.precomputed_dist_path, self.distance_measure + '.txt'))
                # Handle potential NaN and negative values
                dist_mat = np.nan_to_num(dist_mat)
                dist_mat[dist_mat < 0] = 0
                self.dist_timing = time.time() - dist_time_start
            except Exception as e:
                print(f"Error loading precomputed distance matrix: {e}")
                print("Computing distance matrix instead...")
                dist_time_start = time.time()
                dist_mat = cdist(X_np, X_np, metric=self.distance_measure)
                self.dist_timing = time.time() - dist_time_start
        elif self.metric == 'precomputed':
            # X is already a distance matrix
            dist_mat = X_np
            self.dist_timing = 0
        else:
            # Compute distance matrix
            dist_time_start = time.time()
            dist_mat = cdist(X_np, X_np, metric=self.distance_measure)
            self.dist_timing = time.time() - dist_time_start
        
        # Apply DBSCAN clustering
        cluster_time_start = time.time()
        self.labels_ = self.model.fit_predict(dist_mat)
        self.cluster_timing = time.time() - cluster_time_start
        
        return self

    def predict(self, X):
        """
        Predict clustering labels for new data.
        
        Since DBSCAN cannot predict for new data points, we refit the model
        with both the original and new data. This is a common workaround.
        
        Parameters
        ----------
        X : array-like or torch.Tensor of shape (n_samples, n_features)
            New data to predict.
            
        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Cluster labels for each data point.
        """
        if not hasattr(self, 'labels_'):
            raise ValueError("Model has not been fitted yet.")
        
        # DBSCAN does not have a native predict method, so we refit with new data
        # Convert PyTorch tensor to numpy array
        if isinstance(X, torch.Tensor):
            X_np = X.cpu().numpy()
        else:
            X_np = X
            
        # Reshape X if needed
        if X_np.ndim == 3:
            X_np = X_np.reshape(X_np.shape[0], -1)
        
        # Refit the model and return results
        return self.fit(X_np).labels_
