import numpy as np
import multiprocessing
from pytskit.clustering.Cluster import Cluster
import torch

class KmeansCluster(Cluster):
    """
    K-Means Clustering for data points, with configurable parameters, extending ClusterClassifier.

    Parameters
    ----------
    model_kwargs : dict
        Dictionary containing the configuration parameters 'k' and 'max_iter'.
        If a parameter is not specified in the dictionary, a default value will be used.

    Attributes
    ----------
    k : int
        The number of clusters to create.
    max_iter : int
        Maximum number of iterations for the k-means algorithm.
    centroids : numpy.ndarray
        The centroid coordinates of each clustering.
    """

    def __init__(self, k=3, max_iter=300, output_directory=None, n_clusters=None, **kwargs):
        super().__init__(output_directory=output_directory)
        # Use n_clusters if provided, otherwise fall back to k
        self.k = n_clusters if n_clusters is not None else k
        self.max_iter = max_iter
        self.centroids = None

    def fit(self, X):
        """
        Perform k-means clustering on the given data.

        Parameters
        ----------
        X : numpy.ndarray or torch.Tensor
            The input data array, can be 2D (m, n_features) or 3D (m, channels, n_features).
        """
        # 检查并转换输入数据
        if torch.is_tensor(X):
            X_np = X.detach().cpu().numpy()
        else:
            X_np = X

        # 处理输入数据形状
        if len(X_np.shape) == 3:  # 如果是3D数据 (m, channels, n_features)
            m, _, n_features = X_np.shape
        elif len(X_np.shape) == 2:  # 如果是2D数据 (m, n_features)
            m, n_features = X_np.shape
            X_np = X_np.reshape(m, 1, n_features)  # 转换为3D以保持代码一致性
        else:
            raise ValueError(f"Unexpected input shape: {X_np.shape}, expected 2D or 3D array")

        self.centroids = np.zeros((self.k, n_features))
        idx = np.random.randint(0, self.k, size=m)
        D = np.zeros((m, self.k))

        for it in range(self.max_iter):
            old_idx = idx

            # 更新质心
            for j in range(self.k):
                cluster_points = X_np[idx == j, 0, :]
                if len(cluster_points) > 0:
                    self.centroids[j, :] = np.mean(cluster_points, axis=0)
                else:
                    self.centroids[j, :] = np.zeros(n_features)

            # 计算距离矩阵
            for p in range(m):
                for q in range(self.k):
                    D[p, q] = self._euclidean((X_np[p, 0, :], self.centroids[q, :]))

            idx = D.argmin(axis=1)

            if np.array_equal(old_idx, idx):
                break

        self.labels_ = idx
        return self

    def predict(self, X):
        """
        Predict the closest clustering each sample in X belongs to.

        Parameters
        ----------
        X : numpy.ndarray or torch.Tensor
            The input data array, can be 2D (m, n_features) or 3D (m, channels, n_features).

        Returns
        -------
        numpy.ndarray
            Cluster labels for each sample.
        """
        # 检查并转换输入数据
        if torch.is_tensor(X):
            X_np = X.detach().cpu().numpy()
        else:
            X_np = X

        # 处理输入数据形状
        if len(X_np.shape) == 2:  # 如果是2D数据 (m, n_features)
            X_features = X_np
        elif len(X_np.shape) == 3:  # 如果是3D数据 (m, channels, n_features)
            X_features = X_np[:, 0, :]
        else:
            raise ValueError(f"Unexpected input shape: {X_np.shape}, expected 2D or 3D array")

        D = np.zeros((X_features.shape[0], self.k))
        for i in range(self.k):
            D[:, i] = np.linalg.norm(X_features - self.centroids[i], axis=1)
        return D.argmin(axis=1)

    def _kmeans_centroid(self, data):
        idx, X, j, cur_center = data[0], data[1], data[2], data[3]
        # 获取属于当前簇的数据点
        if len(X.shape) == 3:  # 如果是3D数据 (m, channels, n_features)
            cluster_points = X[idx == j, 0, :]
        else:  # 如果是2D数据 (m, n_features)
            cluster_points = X[idx == j]
        
        if len(cluster_points) > 0:
            return np.mean(cluster_points, axis=0)
        
        # 返回正确维度的零向量
        if len(X.shape) == 3:
            return np.zeros(X.shape[2])
        else:
            return np.zeros(X.shape[1])

    def _euclidean(self, data):
        x, y = data
        return np.sqrt(np.sum((x - y) ** 2))
