import numpy as np
import multiprocessing
from pytskit.clustering.Cluster import Cluster

class KDBACluster(Cluster):
    """
    K-DBA Clustering using Dynamic Time Warping Barycenter Averaging.

    Parameters
    ----------
    k : int, optional (default=3)
        The number of clusters to form.
    max_iter : int, optional (default=100)
        Maximum number of iterations of the k-DBA algorithm.
    n_clusters : int, optional (default=None)
        The number of clusters to form. If provided, this parameter overrides k.

    Attributes
    ----------
    centroids : numpy.ndarray
        The centroids of the clusters.
    labels_ : numpy.ndarray
        Labels of each point.
    """

    def __init__(self, k=3, max_iter=100, output_directory=None, n_clusters=None, **kwargs):
        super().__init__(output_directory=output_directory)
        # Use n_clusters if provided, otherwise fall back to k
        self.k = n_clusters if n_clusters is not None else k
        self.max_iter = max_iter
        self.centroids = None
        self.labels_ = None

    def fit(self, X):
        """
        Compute k-DBA clustering.

        Parameters
        ----------
        X : numpy.ndarray
            Training instances to cluster. Shape (n_samples, n_timestamps).

        Returns
        -------
        self : object
            Fitted estimator.
        """
        # Reshape X if it's 3D
        if X.ndim == 3:
            X = X.reshape(X.shape[0], -1)
        m = X.shape[0]
        idx = np.random.randint(0, self.k, size=m)
        self.centroids = np.random.rand(self.k, X.shape[1])
        D = np.zeros((m, self.k))

        for it in range(self.max_iter):
            old_idx = idx.copy()

            # Update centroids using DBA
            with multiprocessing.Pool(self.k) as pool:
                result = pool.map(self._dba_centroid, [(idx, X, j, self.centroids[j, :]) for j in range(self.k)])
            for j, c in enumerate(result):
                self.centroids[j, :] = c

            # Compute distances using cDTW
            args = [(X[p, :], self.centroids[q, :]) for p in range(m) for q in range(self.k)]
            with multiprocessing.Pool() as pool:
                result = pool.map(self._cDTW, args)
            r = 0
            for p in range(m):
                for q in range(self.k):
                    D[p, q] = result[r]
                    r += 1

            idx = D.argmin(axis=1)
            if np.array_equal(old_idx, idx):
                break

        self.labels_ = idx
        return self

    def predict(self, X):
        """
        Predict the closest cluster each sample in X belongs to.

        Parameters
        ----------
        X : numpy.ndarray
            New data to predict. Shape (n_samples, n_timestamps).

        Returns
        -------
        labels : numpy.ndarray
            Index of the cluster each sample belongs to.
        """
        # Reshape X if it's 3D
        if X.ndim == 3:
            X = X.reshape(X.shape[0], -1)
        m = X.shape[0]
        D = np.zeros((m, self.k))

        # Compute distances using cDTW
        args = [(X[p, :], self.centroids[q, :]) for p in range(m) for q in range(self.k)]
        with multiprocessing.Pool() as pool:
            result = pool.map(self._cDTW, args)
        r = 0
        for p in range(m):
            for q in range(self.k):
                D[p, q] = result[r]
                r += 1

        labels = D.argmin(axis=1)
        return labels

    def _cDTW(self, data):
        t, r = data
        N, M = t.shape[0], r.shape[0]
        W = abs(N - M) + 1  # Set window size to the difference in lengths plus one
        D = np.full((N + 1, M + 1), np.inf)

        D[0, 0] = 0
        for i in range(1, N + 1):
            for j in range(max(1, i - W), min(M + 1, i + W)):
                cost = (t[i - 1] - r[j - 1]) ** 2
                D[i, j] = cost + min(D[i - 1, j], D[i - 1, j - 1], D[i, j - 1])

        return np.sqrt(D[N, M])

    def _dba_centroid(self, data):
        idx, X, j, cur_center = data
        cluster_sequences = X[idx == j]
        if len(cluster_sequences) == 0:
            return np.zeros_like(cur_center)
        return self._DBA(cluster_sequences, cur_center)

    def _DBA(self, sequences, initial_center):
        average = initial_center.copy()
        for _ in range(1):  # You can increase iterations if needed
            average = self._DBA_one_iteration(average, sequences)
        return average

    def _DBA_one_iteration(self, C, sequences):
        tuple_association = [[] for _ in range(len(C))]
        for T in sequences:
            path = self._dtw_path(C, T)
            for idx_c, idx_t in path:
                tuple_association[idx_c].append(T[idx_t])

        new_C = np.array([np.mean(values) if values else C[i] for i, values in enumerate(tuple_association)])
        return new_C

    def _dtw_path(self, C, T):
        N, M = len(C), len(T)
        D = np.full((N + 1, M + 1), np.inf)
        D[0, 0] = 0
        for i in range(1, N + 1):
            for j in range(1, M + 1):
                cost = (C[i - 1] - T[j - 1]) ** 2
                D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])

        # Backtracking to find the optimal path
        i, j = N, M
        path = []
        while i > 0 and j > 0:
            path.append((i - 1, j - 1))
            directions = [D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]
            min_direction = np.argmin(directions)
            if min_direction == 0:
                i -= 1
                j -= 1
            elif min_direction == 1:
                i -= 1
            else:
                j -= 1
        path.reverse()
        return path
