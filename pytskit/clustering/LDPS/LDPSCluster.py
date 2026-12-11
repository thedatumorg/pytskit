from pytskit._not_included import require_model
import numpy as np
from pytskit.clustering.Cluster import Cluster
from pytskit.clustering.LDPS.mimic_models import MimicBetaInitModelConvL2

class LDPSCluster(Cluster):
    """
    LDPS (Learning Discriminative Pattern Shapelets) Clustering

    Parameters
    ----------
    output_directory : str
        Directory to save outputs
    n_clusters : int, optional (default=None)
        Number of clusters to form. If None, will be set dynamically based on dataset.
    nkiter : int, optional (default=9)
        Number of iterations for shapelet learning
    ratio_n_shapelets : int, optional (default=10)
        Ratio for number of shapelets calculation
    shapelet_length_ratios : list, optional (default=[0.15, 0.3, 0.45])
        List of ratios for shapelet lengths relative to time series length
    print_loss_every : int, optional (default=1000)
        Print loss every n iterations
    ada_grad : bool, optional (default=True)
        Whether to use adaptive gradient descent
    niter : int, optional (default=1000)
        Number of iterations for initial fitting
    print_approx_loss : bool, optional (default=True)
        Whether to print approximate loss
    """
    def __init__(self, output_directory=None, n_clusters=None, **kwargs):
        
        # Extract LDPS specific parameters first
        require_model("LDPS")
        self.nkiter = kwargs.pop('nkiter', 9) if 'nkiter' in kwargs else 9
        self.ratio_n_shapelets = kwargs.pop('ratio_n_shapelets', 10) if 'ratio_n_shapelets' in kwargs else 10
        self.shapelet_length_ratios = kwargs.pop('shapelet_length_ratios', [0.15, 0.3, 0.45]) if 'shapelet_length_ratios' in kwargs else [0.15, 0.3, 0.45]
        self.print_loss_every = kwargs.pop('print_loss_every', 1000) if 'print_loss_every' in kwargs else 1000
        self.ada_grad = kwargs.pop('ada_grad', True) if 'ada_grad' in kwargs else True
        self.niter = kwargs.pop('niter', 1000) if 'niter' in kwargs else 1000
        self.print_approx_loss = kwargs.pop('print_approx_loss', True) if 'print_approx_loss' in kwargs else True
        
        # Store n_clusters for later use in predict method
        self.n_clusters = n_clusters
        
        # Remove any other parameters that shouldn't go to parent class
        if 'data_dim' in kwargs:
            kwargs.pop('data_dim')
        
        # Initialize parent class with output_directory and remaining kwargs
        super().__init__(output_directory=output_directory)
        
        self.model = None

    def fit(self, X, **kwargs):
        """
        Fit the LDPS clustering model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_timesteps, n_features)
            Training data
        """
        # Convert input to numpy array
        X = np.asarray(X)
        
        # Ensure X is 3D array
        if X.ndim == 2:
            X = X.reshape(X.shape[0], -1, 1)
        elif X.ndim == 1:
            X = X.reshape(1, -1, 1)
            
        n_ts, ts_len = X.shape[:2]
        
        # Calculate shapelet lengths based on time series length
        shapelet_lengths = {}
        for ratio in self.shapelet_length_ratios:
            sz = max(1, int(ratio * ts_len))  # Ensure minimum size of 1
            if sz >= ts_len:
                continue
            n_shapelets = max(1, int(np.log(ts_len - sz) * self.ratio_n_shapelets))
            shapelet_lengths[sz] = n_shapelets

        if not shapelet_lengths:
            # If no valid shapelet lengths were found, use a default
            shapelet_lengths[max(1, int(0.1 * ts_len))] = 1
            print(f"Warning: No valid shapelet lengths found. Using default: {shapelet_lengths}")

        # Initialize and fit the LDPS model
        self.model = MimicBetaInitModelConvL2(
            shapelet_lengths=shapelet_lengths,
            d=X.shape[2],  # Use actual dimension
            print_loss_every=self.print_loss_every,
            ada_grad=self.ada_grad,
            niter=self.niter,
            print_approx_loss=self.print_approx_loss
        )
        
        # Initial fit
        try:
            self.model.fit(X)
            
            # Additional iterations
            for ikiter in range(self.nkiter):
                self.model.partial_fit(X, 1000, (ikiter + 1) * 1000)
        except Exception as e:
            print(f"Error during fitting: {str(e)}")
            print(f"X shape: {X.shape}")
            print(f"Shapelet lengths: {shapelet_lengths}")
            raise e
        
        return self

    def predict(self, X, **kwargs):
        """
        Predict cluster labels for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_timesteps, n_features)
            New data to predict

        Returns
        -------
        labels : array-like of shape (n_samples,)
            Predicted cluster labels
        """
        if self.model is None:
            raise ValueError("Model must be fitted before making predictions")
            
        # Convert input to numpy array
        X = np.asarray(X)
        
        # Ensure X is 3D array
        if X.ndim == 2:
            X = X.reshape(X.shape[0], -1, 1)
        elif X.ndim == 1:
            X = X.reshape(1, -1, 1)
            
        # Transform data using learned shapelets
        data_transformed = self._transform(X)
        
        # Use model's shapelet distances for clustering
        distances = np.zeros((X.shape[0], X.shape[0]))
        for i in range(X.shape[0]):
            for j in range(i + 1, X.shape[0]):
                dist = self.model._compute_approximate_dist(X[i], X[j])
                distances[i, j] = distances[j, i] = dist
                
        # Use hierarchical clustering to determine clusters
        from scipy.cluster.hierarchy import linkage, fcluster
        Z = linkage(distances, method='ward')
        
        # Use n_clusters if it was provided, otherwise use default
        if self.n_clusters is not None:
            n_clusters = self.n_clusters
            # Use n_clusters to cut the dendrogram
            labels = fcluster(Z, t=n_clusters, criterion='maxclust')
        else:
            # Use default behavior (cut at 0.7 * max distance)
            labels = fcluster(Z, t=0.7 * np.max(Z[:, 2]), criterion='distance')
            
        labels = labels - 1  # Convert to 0-based indexing
            
        return labels

    def predict_proba(self, X, **kwargs):
        """
        Compute probabilities of cluster assignments for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_timesteps, n_features)
            New data to predict

        Returns
        -------
        probabilities : array-like of shape (n_samples, n_clusters)
            Probability of each cluster assignment for each sample
        """
        if self.model is None:
            raise ValueError("Model must be fitted before computing probabilities")
            
        # Convert input to numpy array
        X = np.asarray(X)
        
        # Ensure X is 3D array
        if X.ndim == 2:
            X = X.reshape(X.shape[0], -1, 1)
        elif X.ndim == 1:
            X = X.reshape(1, -1, 1)
            
        # Get distances to all points
        distances = np.zeros((X.shape[0], X.shape[0]))
        for i in range(X.shape[0]):
            for j in range(i + 1, X.shape[0]):
                dist = self.model._compute_approximate_dist(X[i], X[j])
                distances[i, j] = distances[j, i] = dist
                
        # Get cluster labels
        labels = self.predict(X)
        n_clusters = len(np.unique(labels))
        
        # Convert distances to probabilities using softmax
        probabilities = np.zeros((X.shape[0], n_clusters))
        for i in range(X.shape[0]):
            cluster_dists = np.array([np.mean(distances[i, labels == c]) for c in range(n_clusters)])
            exp_dists = np.exp(-cluster_dists)
            probabilities[i] = exp_dists / exp_dists.sum()
        
        return probabilities

    def _transform(self, X):
        """Helper method to transform data using learned shapelets"""
        # Convert input to numpy array
        X = np.asarray(X)
        
        # Ensure X is 3D array
        if X.ndim == 2:
            X = X.reshape(X.shape[0], -1, 1)
        elif X.ndim == 1:
            X = X.reshape(1, -1, 1)
            
        n_shapelets = sum(self.model.shapelet_lengths.values())
        data_transformed = np.empty((X.shape[0], n_shapelets))
        for i in range(X.shape[0]):
            data_transformed[i] = self.model._shapelet_transform(X[i])
        return data_transformed
