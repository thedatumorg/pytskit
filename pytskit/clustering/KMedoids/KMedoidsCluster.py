import numpy as np
from pytskit.clustering.Cluster import Cluster
from scipy.spatial.distance import cdist

class KMedoidsCluster(Cluster):
    """
    K-Medoids clustering algorithm implementation.

    Parameters
    ----------
    k : int, optional (default=3)
        The number of clusters to create.
    max_iter : int, optional (default=300)
        The maximum number of iterations to perform.
    n_clusters : int, optional (default=None)
        Alternative parameter for the number of clusters. If provided, this overwrites k.

    Attributes
    ----------
    k : int
        The number of clusters.
    max_iter : int
        The maximum number of iterations.
    medoids : ndarray
        The indices of the medoids.
    medoid_data : ndarray
        The data points corresponding to the medoids.
    labels_ : ndarray
        Cluster labels for each data point.

    Methods
    -------
    fit(X)
        Fit the K-Medoids model to the given data.
    predict(X)
        Predict the closest medoid each sample in X belongs to.
    """

    def __init__(self, k=3, max_iter=300, output_directory=None, n_clusters=None, **kwargs):
        super().__init__(output_directory=output_directory)
        
        # Use n_clusters if provided in kwargs or as a direct parameter
        if 'n_clusters' in kwargs:
            self.k = kwargs['n_clusters']
        elif n_clusters is not None:
            self.k = n_clusters
        else:
            self.k = k
            
        self.max_iter = max_iter
        self.medoids = None
        self.medoid_data = None
        self.labels_ = None

    def fit(self, X):
        """
        Fit the K-Medoids model to the given data.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features) or (n_samples, 1, n_features)
            The input data.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        # Reshape X if it's a 3D array
        if X.ndim == 3:
            X = X.reshape(X.shape[0], -1)
        self.X_ = X
        n_samples = X.shape[0]
        # Initialize medoids randomly
        self.medoids = np.random.choice(n_samples, self.k, replace=False)
        self.medoid_data = X[self.medoids]
        distance_matrix = self._compute_distance_matrix()
        for iteration in range(self.max_iter):
            old_medoids = self.medoids.copy()
            # Assign each point to the nearest medoid
            labels = self._assign_labels(distance_matrix)
            # Update medoids
            self.medoids = self._update_medoids(distance_matrix, labels)
            self.medoid_data = X[self.medoids]
            # Check for convergence
            if np.array_equal(self.medoids, old_medoids):
                break
        self.labels_ = labels
        return self

    def predict(self, X):
        """
        Predict the closest medoid each sample in X belongs to.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features) or (n_samples, 1, n_features)
            New data to predict.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Index of the cluster each sample belongs to.
        """
        # Reshape X if it's a 3D array
        if X.ndim == 3:
            X = X.reshape(X.shape[0], -1)
        distance_matrix = self._compute_distance_to_medoids(X)
        labels = np.argmin(distance_matrix, axis=1)
        return labels

    def _compute_distance_matrix(self):
        """
        Compute the distance matrix for the data X.

        Returns
        -------
        distance_matrix : ndarray of shape (n_samples, n_samples)
            Pairwise distance matrix.
        """
        return cdist(self.X_, self.X_, metric='euclidean')

    def _compute_distance_to_medoids(self, X):
        """
        Compute the distance from each sample in X to each medoid.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input data.

        Returns
        -------
        distance_matrix : ndarray of shape (n_samples, k)
            Distance from each sample to each medoid.
        """
        return cdist(X, self.medoid_data, metric='euclidean')

    def _assign_labels(self, distance_matrix):
        """
        Assign each data point to the closest medoid.

        Parameters
        ----------
        distance_matrix : ndarray of shape (n_samples, n_samples)
            Pairwise distance matrix.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Cluster labels for each data point.
        """
        distances_to_medoids = distance_matrix[:, self.medoids]
        labels = np.argmin(distances_to_medoids, axis=1)
        return labels

    def _update_medoids(self, distance_matrix, labels):
        """
        Update the medoids for each cluster.

        Parameters
        ----------
        distance_matrix : ndarray of shape (n_samples, n_samples)
            Pairwise distance matrix.
        labels : ndarray of shape (n_samples,)
            Cluster labels for each data point.

        Returns
        -------
        new_medoids : ndarray of shape (k,)
            Updated medoid indices.
        """
        new_medoids = np.zeros(self.k, dtype=int)
        for i in range(self.k):
            cluster_indices = np.where(labels == i)[0]
            if len(cluster_indices) == 0:
                # If a cluster is empty, randomly choose a medoid
                new_medoids[i] = np.random.choice(distance_matrix.shape[0])
            else:
                # Compute the total distance to all other points in the cluster
                cluster_distances = distance_matrix[np.ix_(cluster_indices, cluster_indices)]
                total_distances = cluster_distances.sum(axis=1)
                min_index = np.argmin(total_distances)
                new_medoids[i] = cluster_indices[min_index]
        return new_medoids
