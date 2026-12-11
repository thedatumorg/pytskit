import numpy as np
from pytskit.clustering.Cluster import Cluster
from sklearn.cluster import KMeans
import scipy.linalg as LA

class KSCCluster(Cluster):
    """
    K-Spectral Centroid clustering algorithm implementation for time series data.
    
    This algorithm can identify shape patterns in time series, even if they have time shifts or different amplitudes.
    KSC uses a special time series distance measure that can identify sequences with similar shapes but with time shifts and amplitude differences.
    
    References:
    J. Yang and J. Leskovec, "Patterns of Temporal Variation in Online Media" - WSDM'11
    
    Parameters
    ----------
    k : int, optional (default=3)
        Number of clusters, if set to -1, it will be automatically determined based on data labels
    max_iter : int, optional (default=100)
        Maximum number of iterations for the KSC algorithm
    n_runs : int, optional (default=10)
        Number of times to run the algorithm, choosing the best result
    """
    
    def __init__(self, k=3, max_iter=100, n_runs=10, output_directory=None, n_clusters=None, **kwargs):
        """
        Initialize the KSC clusterer

        Parameters
        ----------
        k : int, optional (default=3)
            Number of clusters, if set to -1, it will be automatically determined based on data labels
        max_iter : int, optional (default=100)
            Maximum number of iterations for the KSC algorithm
        n_runs : int, optional (default=10)
            Number of algorithm runs, taking the best result
        output_directory : str, optional
            Output directory
        n_clusters : int, optional
            Alternative way to specify number of clusters (for compatibility with other clustering algorithms)
        """
        super(KSCCluster, self).__init__(output_directory=output_directory)
        
        # Handle both k and n_clusters parameters for compatibility
        if n_clusters is not None:
            self.k = n_clusters
        else:
            self.k = k
            
        self.max_iter = max_iter
        self.n_runs = n_runs
        self.output_directory = output_directory
        self.centroids = None
        self.labels_ = None

    def _shift_series(self, series, shift_amount):
        """
        Shift a time series by a given amount
        
        Parameters
        ----------
        series : numpy.ndarray
            Time series to shift
        shift_amount : int
            Amount to shift (can be negative)
            
        Returns
        -------
        numpy.ndarray
            Shifted time series
        """
        return np.roll(series, shift_amount)
        
    def _compute_distance_with_shift(self, ts1, ts2):
        """
        Compute the distance between two time series considering all possible shifts
        
        Parameters
        ----------
        ts1 : numpy.ndarray
            First time series (centroid)
        ts2 : numpy.ndarray
            Second time series (data point)
            
        Returns
        -------
        tuple
            (min_distance, best_shift)
        """
        n = len(ts2)
        min_dist = float('inf')
        best_shift = 0
        
        # Normalize time series
        ts1_norm = ts1 / (np.linalg.norm(ts1) + 1e-8)
        ts2_norm = ts2 / (np.linalg.norm(ts2) + 1e-8)
        
        # Try different time shifts
        for shift in range(-n//2, n//2):
            # Shift the second time series
            ts2_shifted = self._shift_series(ts2_norm, shift)
            
            # Compute Euclidean distance after shift
            dist = np.sum((ts1_norm - ts2_shifted) ** 2)
            if dist < min_dist:
                min_dist = dist
                best_shift = shift
                
        return min_dist, best_shift

    def _compute_distances_and_shifts(self, X, centroids):
        """
        Compute distances between all data points and centroids, along with best shifts
        
        Parameters
        ----------
        X : numpy.ndarray
            Input data matrix of shape (n_samples, n_timepoints)
        centroids : numpy.ndarray
            Centroid matrix of shape (n_clusters, n_timepoints)
            
        Returns
        -------
        tuple
            (distances, shifts) where distances is (n_samples, n_clusters) and 
            shifts is (n_clusters, n_samples)
        """
        n_samples = X.shape[0]
        n_clusters = centroids.shape[0]
        distances = np.zeros((n_clusters, n_samples))  # Note: shape is (n_clusters, n_samples)
        shifts = np.zeros((n_clusters, n_samples), dtype=int)
        
        for i in range(n_samples):
            for j in range(n_clusters):
                dist, shift = self._compute_distance_with_shift(centroids[j], X[i])
                distances[j, i] = dist
                shifts[j, i] = shift
                
        return distances, shifts
        
    def _compute_centroids(self, X, assign, num_clusters, to_shift=None):
        """
        Compute cluster centroids using the correct KSC spectral method
        
        Parameters
        ----------
        X : numpy.ndarray
            Input data matrix
        assign : numpy.ndarray
            Cluster assignments for each data point
        num_clusters : int
            Number of clusters
        to_shift : numpy.ndarray, optional
            Array of shift amounts for each time series
            
        Returns
        -------
        numpy.ndarray
            Centroids matrix
        """
        n_samples, series_size = X.shape
        centroids = np.zeros((num_clusters, series_size))
        
        # Apply shifts if provided
        shifted = X.copy()
        if to_shift is not None:
            for i in range(n_samples):
                shifted[i] = self._shift_series(X[i], to_shift[i])
        
        for k in range(num_clusters):
            # Get samples in this cluster
            members = shifted[assign == k]
            
            if len(members) == 0:
                # If cluster is empty, use a random sample
                random_idx = np.random.randint(0, n_samples)
                centroids[k] = X[random_idx]
                continue
                
            if members.ndim == 1:
                members = members.reshape(1, -1)
                
            num_members = members.shape[0]
            
            # Compute the special KSC centroid using eigenvalue decomposition
            # This is the key difference from standard k-means
            ssqs = np.tile(np.sum(members**2, axis=1), (series_size, 1))
            aux = members / np.sqrt(ssqs.T)
            
            x_mat = np.dot(aux.T, aux)
            i_mat = num_members * np.eye(series_size)
            m_mat = i_mat - x_mat
            
            try:
                # Get the eigenvector corresponding to the smallest eigenvalue
                _, eig_vectors = LA.eigh(m_mat, eigvals=(0, 0))
                centroid = eig_vectors[:, 0].real
                
                # Ensure consistent orientation
                if centroid.sum() < 0:
                    centroid = -centroid
                    
                centroids[k] = centroid
            except:
                # Fallback to mean if eigenvalue decomposition fails
                centroids[k] = np.mean(members, axis=0)
                
        return centroids
        
    def _ksc_single_run(self, X, k=None):
        """
        Run the KSC algorithm once (corrected implementation)

        Parameters
        ----------
        X : numpy.ndarray
            Input data matrix
        k : int, optional
            Number of clusters to use, if None, uses self.k

        Returns
        -------
        tuple
            (centroids, assign, best_shifts, final_cost)
        """
        if k is None:
            k = self.k
            
        n_samples, n_timepoints = X.shape
        
        # Random initialization
        assign = np.random.randint(0, k, n_samples)
        centroids = self._compute_centroids(X, assign, k)
        
        # Iterative optimization
        prev_assign = None
        best_shifts = None
        
        for iteration in range(self.max_iter):
            # Calculate distance matrix and shifts
            cent_dists, shifts = self._compute_distances_and_shifts(X, centroids)
            
            # Assign samples to nearest centroid
            assign = cent_dists.argmin(axis=0)
            
            # Record the best shift for each sample
            best_shifts = np.zeros(n_samples, dtype=int)
            for i in range(n_samples):
                best_shifts[i] = shifts[assign[i], i]
            
            # Check convergence
            if prev_assign is not None and np.array_equal(prev_assign, assign):
                break
                
            prev_assign = assign.copy()
                
            # Update centroids using the best shifts
            centroids = self._compute_centroids(X, assign, k, best_shifts)
        
        # Calculate final cost
        final_distances, _ = self._compute_distances_and_shifts(X, centroids)
        final_cost = np.sum(np.min(final_distances, axis=0))
        
        return centroids, assign, best_shifts, final_cost
        
    def fit(self, X, y=None):
        """
        Perform clustering on input data X
        
        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            Training data
        y : array-like, shape = [n_samples], optional
            Target values, used to automatically determine number of clusters (when k=-1)
            
        Returns
        -------
        self : Returns an instance of self
        """
        # Data preparation
        X = np.asarray(X)
        if len(X.shape) == 3:
            # If X is 3D, we take the first channel, as KSC only processes univariate time series
            X = X[:, 0, :]
        
        # If k is set to -1 and label data is available, automatically determine number of clusters
        actual_k = self.k
        if self.k == -1 and y is not None:
            unique_labels = np.unique(y)
            actual_k = len(unique_labels)
            print(f"Automatically setting number of clusters to: {actual_k} (based on data labels)")
        elif self.k == -1:
            # If k is set to -1 but no label data is provided, use default value 3
            actual_k = 3
            print("Warning: k is set to -1 but no label data is provided, using default value k=3")
        
        # Run multiple times, select result with lowest cost
        best_cost = float('inf')
        best_centroids = None
        best_labels = None
        
        for i in range(self.n_runs):
            centroids, labels, shifts, cost = self._ksc_single_run(X, k=actual_k)
            if cost < best_cost:
                best_cost = cost
                best_centroids = centroids
                best_labels = labels
        
        self.centroids = best_centroids
        self.labels_ = best_labels
        
        return self
        
    def predict(self, X):
        """
        Predict the closest cluster for new data points
        
        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            New data points
            
        Returns
        -------
        labels : array, shape = [n_samples]
            Predicted cluster label for each point
        """
        X = np.asarray(X)
        if len(X.shape) == 3:
            # If X is 3D, we take the first channel
            X = X[:, 0, :]
             
        if self.centroids is None:
            raise ValueError("Must call fit method first for training")
              
        # Calculate distance of each sample to each centroid
        distances, _ = self._compute_distances_and_shifts(X, self.centroids)
        
        # Assign each sample to nearest centroid
        labels = np.argmin(distances, axis=0)
        
        return labels
