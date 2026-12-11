import numpy as np
import time
import torch
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.stattools import pacf
from pytskit.clustering.Cluster import Cluster
from scipy.spatial.distance import cdist

class ARLPCCCluster(Cluster):
    """
    AutoRegressive Linear Prediction Cepstral Coefficients clustering algorithm implementation.
    
    This algorithm extracts features from time series using AutoRegressive model coefficients,
    transforms them to LPCC (Linear Prediction Cepstral Coefficients),
    then applies K-Medoids clustering on these features.
    
    Parameters
    ----------
    max_iter : int, optional (default=300)
        The maximum number of iterations for K-Medoids.
    ar_order : int, optional (default=None)
        The order of the AR model. If None, it will be automatically determined.
    max_ar_order : int, optional (default=10)
        The maximum AR order to consider when automatically determining the order.
    
    Attributes
    ----------
    n_clusters : int
        The number of clusters.
    max_iter : int
        The maximum number of iterations.
    labels_ : ndarray
        Cluster labels for each data point.
    """
    
    def __init__(self, n_clusters=3, max_iter=300, ar_order=None, max_ar_order=10,
                 output_directory=None, **kwargs):
        super().__init__(output_directory=output_directory)
        
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.ar_order = ar_order
        self.max_ar_order = max_ar_order
        self.labels_ = None
    
    def lpcc(self, ar_params):
        """
        Convert AutoRegressive parameters to Linear Prediction Cepstral Coefficients.
        
        Parameters
        ----------
        ar_params : ndarray
            AutoRegressive model parameters.
            
        Returns
        -------
        lpcc_features : ndarray
            Linear Prediction Cepstral Coefficients.
        """
        # AR parameters typically include a constant term and autoregressive coefficients
        # First separate these values
        a0 = ar_params[0]  # constant term/intercept
        a = ar_params[1:]  # AR coefficients
        
        # LPCC calculation
        p = len(a)  # AR order
        c = np.zeros(p + 1)  # cepstral coefficients
        
        # Calculate the first cepstral coefficient
        if a0 > 0:
            c[0] = np.log(a0)
        else:
            c[0] = 0  # avoid log(0) or log(negative)
        
        # Calculate the remaining cepstral coefficients
        for n in range(1, p + 1):
            c[n] = a[n-1]  # initialize to AR coefficient
            
            # Apply recursive formula
            for k in range(1, n):
                c[n] += (k / n) * c[k] * a[n-k-1]
        
        return c
        
    def find_best_order(self, X):
        """
        Find the best AR order using partial autocorrelation function.
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_timestamps)
            Time series data.
            
        Returns
        -------
        best_order : int
            The best AR order.
        """
        if self.ar_order is not None:
            return self.ar_order
            
        # Use the average PACF of all time series to determine
        max_order = min(self.max_ar_order, X.shape[1] // 4)  # prevent overfitting with high orders
        avg_pacf = np.zeros(max_order + 1)
        
        for series in X:
            # Calculate PACF and take absolute value
            try:
                pacf_values = np.abs(pacf(series, nlags=max_order, method='ols'))
                avg_pacf += pacf_values
            except:
                continue
                
        avg_pacf /= X.shape[0]  # take average
        
        # Find the first lag below the threshold
        threshold = 2 / np.sqrt(X.shape[1])  # traditional threshold
        for i in range(1, len(avg_pacf)):
            if avg_pacf[i] < threshold:
                return i - 1
                
        return min(3, max_order)  # return a reasonable default
        
    def fit(self, X):
        """
        Fit the AR LPCC clustering model to the given data.
        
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
        
        # Determine AR model order
        ar_order = self.find_best_order(X_np)
        print(f"Using AR order: {ar_order}")
        
        # Extract AR coefficients and convert to LPCC features
        coeff_features = np.zeros((X_np.shape[0], ar_order + 1))
        for i, series in enumerate(X_np):
            try:
                # Ensure series is a 1D array
                if isinstance(series, np.ndarray) and series.ndim > 1:
                    series = series.flatten()
                
                # Convert to pandas Series
                series_pd = pd.Series(series)
                
                # Fit AR model
                res = AutoReg(series_pd, lags=ar_order, old_names=True).fit()
                
                # Convert AR coefficients to LPCC
                coeff_features[i, :] = self.lpcc(res.params)
            except Exception as e:
                print(f"AR-LPCC processing failed for series {i}: {e}")
                # Use zeros in case of failure
                coeff_features[i, :] = np.zeros(ar_order + 1)
        
        # Calculate distance matrix
        dist_time_start = time.time()
        dist_mat = np.nan_to_num(cdist(coeff_features, coeff_features, metric='euclidean'))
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