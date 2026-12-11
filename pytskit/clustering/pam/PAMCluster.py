import numpy as np
import torch
from sklearn.metrics import pairwise_distances
from pytskit.clustering.Cluster import Cluster


class PartitioningAroundMedoidsCluster(Cluster):
    """
    Partitioning Around Medoids (PAM) clustering.

    This class implements the classic PAM algorithm, where cluster centers
    are restricted to be actual data points (medoids) instead of arbitrary
    means. It minimizes the sum of distances between samples and the
    medoid of their assigned cluster.

    The implementation supports both NumPy arrays and PyTorch tensors as
    input. Internally, all data is converted to NumPy and Euclidean
    pairwise distances are used via scikit-learn's
    :func:`sklearn.metrics.pairwise_distances`.

    Parameters
    ----------
    n_clusters : int, optional (default=3)
        Number of clusters (medoids) to form.
    max_iter : int, optional (default=100)
        Maximum number of PAM update iterations. The algorithm terminates
        early if the medoids do not change between iterations.
    output_directory : str or None, optional (default=None)
        Optional directory path for saving outputs or logs, passed to the
        base :class:`Cluster` class.
    **kwargs :
        Additional keyword arguments are accepted for compatibility with
        the :class:`Cluster` base class, but are not used directly in this
        implementation.

    Attributes
    ----------
    n_clusters : int
        Number of medoids / clusters used by the model.
    max_iter : int
        Maximum number of optimization iterations.
    medoids_idx_ : np.ndarray or None
        Array of shape ``(n_clusters,)`` containing the indices of the
        medoid points in the training dataset.
    medoids_ : np.ndarray or None
        Array of shape ``(n_clusters, n_features)`` containing the medoid
        vectors (rows drawn from the fitted input data).
    labels_ : np.ndarray or None
        Array of shape ``(n_samples,)`` containing the cluster assignment
        for each training sample.

    """
    def __init__(self, n_clusters=3, max_iter=100, output_directory=None, **kwargs):
        super().__init__(output_directory=output_directory)
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.medoids_idx_ = None   # indices in training set
        self.medoids_ = None       # actual medoid vectors
        self.labels_ = None

    def _to_numpy(self, X):
        if isinstance(X, torch.Tensor):
            X = X.detach().cpu().numpy()
        return np.asarray(X)

    def fit(self, X):
        """
        Fit the Partitioning Around Medoids model.

        This method runs the PAM optimization procedure starting from a
        random set of medoids. At each iteration, it evaluates all
        possible single-point swaps (medoid ↔ non-medoid) and accepts
        the swap that yields the greatest reduction in total cost
        (sum of distances to medoids). The process stops when no swap
        improves the solution or when ``max_iter`` is reached.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data used to learn the medoids and cluster
            assignments. Can be a NumPy array or a PyTorch tensor.

        Returns
        -------
        PartitioningAroundMedoidsCluster
            The fitted clustering instance with attributes
            ``medoids_idx_``, ``medoids_``, and ``labels_`` populated.
        """
        X = self._to_numpy(X)

        # compute pairwise distance matrix
        D = pairwise_distances(X, metric="euclidean")  # (n_samples, n_samples)

        n_samples = D.shape[0]
        self.medoids_idx_ = np.random.choice(n_samples, size=self.n_clusters, replace=False)

        labels = np.argmin(D[self.medoids_idx_, :], axis=0)
        costs = np.min(D[self.medoids_idx_, :], axis=0)
        total_cost = np.sum(costs)

        for it in range(self.max_iter):
            best_medoids = self.medoids_idx_.copy()
            best_labels = labels.copy()
            best_cost = total_cost

            for i in range(self.n_clusters):
                for j in range(n_samples):
                    medoids_test = self.medoids_idx_.copy()
                    medoids_test[i] = j

                    labels_test = np.argmin(D[medoids_test, :], axis=0)
                    costs_test = np.min(D[medoids_test, :], axis=0)
                    total_cost_test = np.sum(costs_test)

                    if total_cost_test < best_cost:
                        best_medoids = medoids_test
                        best_labels = labels_test
                        best_cost = total_cost_test

            if np.array_equal(self.medoids_idx_, best_medoids):
                break

            self.medoids_idx_ = best_medoids
            labels = best_labels
            total_cost = best_cost

        self.labels_ = labels
        self.medoids_ = X[self.medoids_idx_]  # store actual medoid vectors
        return self
    
    def predict(self, X):
        """
        Assign cluster labels to new samples.

        This method assigns each sample in ``X`` to the nearest medoid
        learned during :meth:`fit`, using Euclidean distance.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples to be assigned to clusters. May be a NumPy array
            or a PyTorch tensor; internally converted to NumPy.

        Returns
        -------
        np.ndarray
            Array of shape ``(n_samples,)`` containing the index of the
            assigned cluster (from ``0`` to ``n_clusters - 1``) for each
            input sample.

        Raises
        ------
        RuntimeError
            If the model has not been fitted yet (i.e., ``medoids_`` is
            still ``None``).
        """
        if self.medoids_ is None:
            raise RuntimeError("Model has not been fitted yet.")

        X = self._to_numpy(X)

        # distance from each medoid to each sample in X
        from sklearn.metrics import pairwise_distances
        D = pairwise_distances(self.medoids_, X, metric="euclidean")  # (k, n_samples)

        labels = np.argmin(D, axis=0)
        return labels
    