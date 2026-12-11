import math
import numpy as np
import multiprocessing
from numpy.random import randint
from numpy.linalg import norm, eigh
from numpy.fft import fft, ifft
from pytskit.clustering.Cluster import Cluster


def zscore(a, axis=0, ddof=0):
    a = np.asanyarray(a)
    mns = a.mean(axis=axis)
    sstd = a.std(axis=axis, ddof=ddof)

    if axis and mns.ndim < a.ndim:
        res = ((a - np.expand_dims(mns, axis=axis)) /
               np.expand_dims(sstd, axis=axis))
    else:
        res = (a - mns) / sstd

    return np.nan_to_num(res)


def roll_zeropad(a, shift, axis=None):
    a = np.asanyarray(a)

    if shift == 0:
        return a

    if axis is None:
        n = a.size
        reshape = True
    else:
        n = a.shape[axis]
        reshape = False

    if np.abs(shift) > n:
        res = np.zeros_like(a)
    elif shift < 0:
        shift += n
        zeros = np.zeros_like(a.take(np.arange(n-shift), axis))
        res = np.concatenate((a.take(np.arange(n-shift, n), axis), zeros), axis)
    else:
        zeros = np.zeros_like(a.take(np.arange(n-shift, n), axis))
        res = np.concatenate((zeros, a.take(np.arange(n-shift), axis)), axis)

    if reshape:
        return res.reshape(a.shape)
    else:
        return res


def _ncc_c_3dim(data):
    x, y = data[0], data[1]
    den = norm(x, axis=(0, 1)) * norm(y, axis=(0, 1))

    if den < 1e-9:
        den = np.inf

    x_len = x.shape[0]
    fft_size = 1 << (2*x_len-1).bit_length()

    cc = ifft(fft(x, fft_size, axis=0) * np.conj(fft(y, fft_size, axis=0)), axis=0)
    cc = np.concatenate((cc[-(x_len-1):], cc[:x_len]), axis=0)

    return np.real(cc).sum(axis=-1) / den


def _sbd(x, y):
    ncc = _ncc_c_3dim([x, y])
    idx = np.argmax(ncc)
    yshift = roll_zeropad(y, (idx + 1) - max(len(x), len(y)))

    return yshift


def collect_shift(data):
    x, cur_center = data[0], data[1]
    if np.all(cur_center==0):
        return x
    else:
        return _sbd(cur_center, x)


def _extract_shape(idx, x, j, cur_center):
    _a=[]
    for i in range(len(idx)):
        if idx[i] == j:
            _a.append(collect_shift([x[i], cur_center]))

    a = np.array(_a)
    
    if len(a) == 0:
        indices = np.random.choice(x.shape[0], 1)
        return np.squeeze(x[indices].copy())
        #return np.zeros((x.shape[1]))

    columns = a.shape[1]
    y = zscore(a, axis=1, ddof=1)

    s = np.dot(y[:, :, 0].transpose(), y[:, :, 0])
    p = np.empty((columns, columns))
    p.fill(1.0/columns)
    p = np.eye(columns) - p
    m = np.dot(np.dot(p, s), p)

    _, vec = eigh(m)
    centroid = vec[:, -1]

    finddistance1 = np.sum(np.linalg.norm(a - centroid.reshape((x.shape[1], 1)), axis=(1, 2)))
    finddistance2 = np.sum(np.linalg.norm(a + centroid.reshape((x.shape[1], 1)), axis=(1, 2)))

    if finddistance1 >= finddistance2:
        centroid *= -1

    return zscore(centroid, ddof=1)


def _kshape(x, k, centroid_init='zero', max_iter=100, n_jobs=1):
    # If x is 2D (univariate time series), add a channel dimension to make it 3D.
    if x.ndim == 2:
        x = x[:, :, np.newaxis]  # Now x has shape (n_samples, series_length, 1)

    m = x.shape[0]
    idx = randint(0, k, size=m)
    
    if centroid_init == 'zero':
        centroids = np.zeros((k, x.shape[1], x.shape[2]))
    elif centroid_init == 'random':
        indices = np.random.choice(x.shape[0], k)
        centroids = x[indices].copy()
    
    distances = np.empty((m, k))
    
    for it in range(max_iter):
        old_idx = idx

        for j in range(k):
            for d in range(x.shape[2]):
                centroids[j, :, d] = _extract_shape(
                    idx, 
                    np.expand_dims(x[:, :, d], axis=2), 
                    j, 
                    np.expand_dims(centroids[j, :, d], axis=1)
                )
        pool = multiprocessing.Pool(n_jobs)
        args = []
        for p in range(m):
            for q in range(k):
                args.append([x[p, :], centroids[q, :]])
        result = pool.map(_ncc_c_3dim, args)
        pool.close()
        r = 0
        for p in range(m):
            for q in range(k):
                distances[p, q] = 1 - result[r].max()
                r = r + 1

        idx = distances.argmin(1)
        if np.array_equal(old_idx, idx):
            break

    return idx, centroids


def kshape(x, k, centroid_init='zero', max_iter=100):
    idx, centroids = _kshape(np.array(x), k, centroid_init=centroid_init, max_iter=max_iter)
    clusters = []
    for i, centroid in enumerate(centroids):
        series = []
        for j, val in enumerate(idx):
            if i == val:
                series.append(j)
        clusters.append((centroid, series))

    return clusters



class KShapeCluster(Cluster):
    """
    K-Shape clustering for (univariate or multivariate) time series.

    This class implements the K-Shape clustering algorithm, where clusters
    are determined by representative centroids derived from Shape-based Distance (SBD). It wraps an underlying `_kshape` implementation and provides
    a simple `fit` / `predict` interface compatible with the pytskit clustering
    framework.

    The input time series can be provided either as:

    - 2D arrays of shape ``(n_samples, series_length)`` (univariate), or
    - 3D arrays of shape ``(n_samples, n_channels, series_length)`` (multivariate).

    Internally, univariate inputs are automatically expanded to 3D by adding a
    trailing singleton channel dimension.

    Parameters
    ----------
    n_clusters : int, optional (default=3)
        Number of clusters to form.
    centroid_init : {"zero", ...}, optional (default="zero")
        Strategy for centroid initialization, passed directly to the
        underlying `_kshape` routine. The exact set of allowed values depends
        on that implementation.
    max_iter : int, optional (default=100)
        Maximum number of K-Shape update iterations.
    n_jobs : int or None, optional (default=None)
        Number of parallel processes to use when computing distances:
        
        - If ``None``, uses a single process.
        - If ``-1``, uses all available CPU cores.
        - Otherwise, uses the given number of processes.
    output_directory : str or None, optional (default=None)
        Optional directory for saving outputs or logs, passed to the
        :class:`Cluster` base class.

    Attributes
    ----------
    n_clusters : int
        Number of clusters used by the model.
    centroid_init : str
        Strategy used for centroid initialization.
    max_iter : int
        Maximum number of iterations used during fitting.
    n_jobs : int
        Number of parallel worker processes used for distance computation.
    labels_ : np.ndarray or None
        Cluster labels for each training sample. Shape ``(n_samples,)``.
    centroids_ : np.ndarray or None
        Learned cluster centroids of shape
        ``(n_clusters, series_length, n_channels)``.
    """

    labels_= None
    centroids_ = None

    def __init__(self, n_clusters=3, centroid_init='zero', max_iter=100, n_jobs=None, output_directory=None):
        super().__init__(output_directory=output_directory)
        self.n_clusters = n_clusters
        self.centroid_init = centroid_init
        self.max_iter = max_iter
        if n_jobs is None:
            self.n_jobs=1
        elif n_jobs == -1:
            self.n_jobs = multiprocessing.cpu_count()
        else:
            self.n_jobs=n_jobs
        
    
    def fit(self, X):
        """
        Fit the K-Shape clustering model.

        This method runs the K-Shape algorithm on the provided time series
        and stores the resulting centroids and training labels.

        Parameters
        ----------
        X : array-like or torch.Tensor
            Input time series data. Accepted shapes:

            - ``(n_samples, series_length)`` for univariate series, or
            - ``(n_samples, n_channels, series_length)`` for multivariate.

            If a PyTorch tensor is provided, it is converted to a NumPy array
            via ``X.numpy()`` before further processing.

        Returns
        -------
        KShapeCluster
            The fitted clustering instance, with ``labels_`` and
            ``centroids_`` populated.
        """
        # If X is a torch tensor, convert to a NumPy array for consistency
        if hasattr(X, 'numpy'):
            X = X.numpy()
        
        # Ensure that X is a 3D array.
        # If it is 2D (shape: [n_samples, series_length]), add a channel dimension.
        if X.ndim == 2:
            X = np.expand_dims(X, axis=-1)
        
        # Continue with the rest of the code
        clusters = self._fit(X, self.n_clusters, self.centroid_init, self.max_iter, self.n_jobs)
        self.labels_ = np.zeros(X.shape[0])
        self.centroids_ = np.zeros((self.n_clusters, X.shape[1], X.shape[2]))
        for i in range(self.n_clusters):
            self.labels_[clusters[i][1]] = i
            self.centroids_[i] = clusters[i][0]
        return self
    

    def predict(self, X):
        """
        Assign cluster labels to new time series.

        This method assigns each input series to the closest learned centroid
        using the same normalized cross-correlation-based distance that was
        used during fitting.

        Parameters
        ----------
        X : array-like
            Input time series data. Accepted shapes:

            - ``(n_samples, series_length)`` for univariate, or
            - ``(n_samples, n_channels, series_length)`` for multivariate.

        Returns
        -------
        np.ndarray
            Array of shape ``(n_samples,)`` containing the index of the
            assigned cluster for each input sample.
        """
        labels, _ = self._predict(X,self.centroids_)
        return labels
        
    
    def _predict(self, x, centroids):
        # If x is 2D, add a channel dimension.
        if x.ndim == 2:
            x = x[:, :, np.newaxis]

        m = x.shape[0]
        idx = randint(0, self.n_clusters, size=m)
        distances = np.empty((m, self.n_clusters))
        
        pool = multiprocessing.Pool(self.n_jobs)
        args = []
        for p in range(m):
            for q in range(self.n_clusters):
                args.append([x[p, :], centroids[q, :]])
        result = pool.map(_ncc_c_3dim, args)
        pool.close()
        r = 0
        for p in range(m):
            for q in range(self.n_clusters):
                distances[p, q] = 1 - result[r].max()
                r = r + 1
        
        idx = distances.argmin(1)
        return idx, centroids
    
    
    def _fit(self,x, k, centroid_init='zero', max_iter=100,n_jobs=1):
        idx, centroids = _kshape(np.array(x), k, centroid_init=centroid_init, max_iter=max_iter, n_jobs=n_jobs)
        clusters = []
        for i, centroid in enumerate(centroids):
            series = []
            for j, val in enumerate(idx):
                if i == val:
                    series.append(j)
            clusters.append((centroid, series))
    
        return clusters