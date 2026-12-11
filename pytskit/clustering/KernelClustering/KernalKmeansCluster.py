import numpy as np
from sklearn.utils import check_random_state
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics import pairwise_distances

class KernalKMeansCluster(BaseEstimator, ClusterMixin):
    """
    Kernel K-means Clustering with specified distance measure and gamma parameter for RBF kernel.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters. This can be dynamically set based on dataset.
    gamma : float, default=0.01
        Parameter for the RBF kernel.
    max_iter : int, default=100
        Maximum number of iterations.
    tol : float, default=1e-3
        Tolerance for convergence.
    k : int, default=None
        Alternative parameter for number of clusters. If provided, overwrites n_clusters.
    """

    def __init__(self, n_clusters=3, gamma=0.01, max_iter=100, tol=1e-3, k=None, **kwargs):
        super().__init__()
        # Priority: kwargs['n_clusters'] > k > n_clusters
        if 'n_clusters' in kwargs:
            self.n_clusters = kwargs['n_clusters']
        elif k is not None:
            self.n_clusters = k
        else:
            self.n_clusters = n_clusters
        self.gamma = gamma
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, dist_mat, distance_measure='euclidean'):
        """
        Fit the Kernel K-means model using a distance matrix.

        Parameters
        ----------
        dist_mat : np.ndarray
            Pairwise distance matrix of shape (n_samples, n_samples) or raw data of shape (n_samples, n_features).
        distance_measure : str, default='euclidean'
            Type of distance measure ('euclidean' for RBF kernel or precomputed kernel matrix).

        Returns
        -------
        self : KernelKMeans
            Fitted model with clustering labels.
        """
        if dist_mat.ndim > 2:
            dist_mat = dist_mat.reshape(dist_mat.shape[0], -1)

        n_samples = dist_mat.shape[0]

        if distance_measure == 'euclidean':
            squared_distances = pairwise_distances(dist_mat, metric='euclidean', squared=True)
            K = np.exp(-self.gamma * squared_distances)
        else:
            K = dist_mat

        assert K.shape == (n_samples, n_samples), "Kernel matrix K must be a square matrix."

        self.sample_weight_ = np.ones(n_samples)
        rs = check_random_state(9)
        self.labels_ = rs.randint(self.n_clusters, size=n_samples)

        dist = np.zeros((n_samples, self.n_clusters))
        self.within_distances_ = np.zeros(self.n_clusters)

        for iteration in range(self.max_iter):
            dist.fill(0)
            self._compute_dist(K, dist, self.within_distances_, update_within=True)

            labels_old = self.labels_.copy()
            self.labels_ = dist.argmin(axis=1)

            n_changed = np.sum(self.labels_ != labels_old)
            if n_changed / n_samples < self.tol:
                break

        self.X_fit_ = dist_mat
        return self

    def predict(self, dist_mat):
        """
        Predict the closest clustering each sample in dist_mat belongs to.

        Parameters
        ----------
        dist_mat : np.ndarray
            Pairwise distance matrix of shape (n_samples, n_samples).

        Returns
        -------
        np.ndarray
            Cluster labels for each sample.
        """
        if dist_mat.ndim > 2:
            dist_mat = dist_mat.reshape(dist_mat.shape[0], -1)
        else:
            dist_mat = np.squeeze(dist_mat)
        squared_distances = pairwise_distances(dist_mat, self.X_fit_, metric='euclidean', squared=True)
        K = np.exp(-self.gamma * squared_distances)
        dist = np.zeros((dist_mat.shape[0], self.n_clusters))
        self._compute_dist(K, dist, self.within_distances_, update_within=False)
        return dist.argmin(axis=1)

    def _compute_dist(self, K, dist, within_distances, update_within):
        """Compute distance matrix using the kernel trick."""
        sw = self.sample_weight_

        for j in range(self.n_clusters):
            mask = self.labels_ == j
            denom = sw[mask].sum()
            denomsq = denom ** 2

            if update_within:
                KK = K[np.ix_(mask, mask)]  # Use np.ix_ for correct indexing
                dist_j = np.sum(np.outer(sw[mask], sw[mask]) * KK) / denomsq
                within_distances[j] = dist_j
                dist[:, j] += dist_j
            else:
                dist[:, j] += within_distances[j]

            dist[:, j] -= 2 * np.sum(sw[mask] * K[:, mask], axis=1) / denom
