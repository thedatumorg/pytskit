
from numba import njit, prange, objmode

import numpy as np
import numpy as _np
from scipy.spatial.distance import cdist, pdist
from sklearn.metrics.pairwise import euclidean_distances, pairwise_distances
import torch as _torch


class EmptyClusterError(Exception):
    def __init__(self, message=""):
        super().__init__()
        self.message = message

    def __str__(self):
        if len(self.message) > 0:
            suffix = " (%s)" % self.message
        else:
            suffix = ""
        return "Cluster assignments lead to at least one empty cluster" + \
               suffix


def check_no_empty_cluster(labels, n_clusters):
    """Check that all clusters have at least one sample assigned.
    """

    for k in range(n_clusters):
        if np.sum(labels == k) == 0:
            raise EmptyClusterError

def compute_inertia(distances, assignments, squared=True):
    """Derive inertia (average of squared distances) from pre-computed
    distances and assignments.

    Examples
    --------
    >>> dists = numpy.array([[1., 2., 0.5], [0., 3., 1.]])
    >>> assign = numpy.array([2, 0])
    >>> _compute_inertia(dists, assign)
    0.125
    """
    n_ts = distances.shape[0]
    if squared:
        return np.sum(distances[np.arange(n_ts),
                                   assignments] ** 2) / n_ts
    else:
        return np.sum(distances[np.arange(n_ts), assignments]) / n_ts

def check_initial_guess(init, n_clusters):
    if hasattr(init, '__array__'):
        assert init.shape[0] == n_clusters, \
            "Initial guess index array must contain {} samples," \
            " {} given".format(n_clusters, init.shape[0])

class NotAnArray:
    """An object that is convertible to an array.

    Parameters
    ----------
    data : array-like
        The data.
    """

    def __init__(self, data):
        self.data = np.asarray(data)

    def __array__(self, dtype=None, copy=None):
        return self.data

    def __array_function__(self, func, types, args, kwargs):
        if func.__name__ == "may_share_memory":
            return True
        raise TypeError("Don't want to call array_function {}!".format(func.__name__))

class PyTorchLinalg:
    def __init__(self):
        self.inv = _torch.linalg.inv
        self.norm = _torch.linalg.norm

class PyTorchRandom:
    def __init__(self):
        self.rand = _torch.rand
        self.randint = _torch.randint
        self.randn = _torch.randn

    @staticmethod
    def normal(loc=0.0, scale=1.0, size=(1,)):
        if not hasattr(size, "__iter__"):
            size = (size,)
        return _torch.normal(mean=loc, std=scale, size=size)

    @staticmethod
    def uniform(low=0.0, high=1.0, size=(1,), dtype=None):
        if not hasattr(size, "__iter__"):
            size = (size,)
        if low >= high:
            raise ValueError("Upper bound must be higher than lower bound")
        return (high - low) * _torch.rand(*size, dtype=dtype) + low

class PyTorchTesting:
    def __init__(self):
        self.assert_allclose = _torch.allclose
        self.assert_equal = _torch.testing.assert_close

class PyTorchBackend(object):
    """Class for the PyTorch  backend."""

    def __init__(self):
        self.backend_string = "pytorch"

        self.linalg = PyTorchLinalg()
        self.random = PyTorchRandom()
        self.testing = PyTorchTesting()

        self.int8 = _torch.int8
        self.int16 = _torch.int16
        self.int32 = _torch.int32
        self.int64 = _torch.int64
        self.float32 = _torch.float32
        self.float64 = _torch.float64
        self.complex64 = _torch.complex64
        self.complex128 = _torch.complex128

        self.abs = _torch.abs
        self.any = _torch.any
        self.arange = _torch.arange
        self.argmax = _torch.argmax
        self.argmin = _torch.argmin
        self.dbl_max = _torch.finfo(_torch.double).max
        self.ceil = _torch.ceil
        self.diag = _torch.diag
        self.empty = _torch.empty
        self.exp = _torch.exp
        self.eye = _torch.eye
        self.floor = _torch.floor
        self.full = _torch.full
        self.hstack = _torch.hstack
        self.inf = _torch.inf
        self.is_array = _torch.is_tensor
        self.isfinite = _torch.isfinite
        self.isnan = _torch.isnan
        self.log = _torch.log
        self.max = _torch.max
        self.mean = _torch.mean
        self.median = _torch.median
        self.min = _torch.min
        self.nan = _torch.nan
        self.pairwise_euclidean_distances = _torch.cdist
        self.reshape = _torch.reshape
        self.round = _torch.round
        self.sum = _torch.sum
        self.vstack = _torch.vstack
        self.zeros = _torch.zeros
        self.zeros_like = _torch.zeros_like

    @staticmethod
    def all(x, axis=None):
        if not _torch.is_tensor(x):
            x = _torch.tensor(x)
        if axis is None:
            return x.bool().all()
        if isinstance(axis, int):
            return _torch.all(x.bool(), axis)
        if len(axis) == 1:
            return _torch.all(x, *axis)
        axis = list(axis)
        for i_axis, one_axis in enumerate(axis):
            if one_axis < 0:
                axis[i_axis] = x.ndim() + one_axis
        new_axis = tuple(k - 1 if k >= 0 else k for k in axis[1:])
        return all(_torch.all(x.bool(), axis[0]), new_axis)

    def array(self, val, dtype=None):
        if _torch.is_tensor(val):
            if dtype is None or val.dtype == dtype:
                return val.clone()
            return self.cast(val, dtype=dtype)

        elif isinstance(val, _np.ndarray):
            tensor = self.from_numpy(val)
            if dtype is not None and tensor.dtype != dtype:
                tensor = self.cast(tensor, dtype=dtype)

            return tensor

        elif isinstance(val, (list, tuple)) and len(val):
            tensors = [self.array(tensor, dtype=dtype) for tensor in val]
            return _torch.stack(tensors)

        return _torch.tensor(val, dtype=dtype)

    @staticmethod
    def belongs_to_backend(x):
        return "torch" in f"{type(x)}".lower()

    def cast(self, x, dtype):
        if _torch.is_tensor(x):
            return x.to(dtype=dtype)
        return self.array(x, dtype=dtype)

    @staticmethod
    def cdist(x, y, metric="euclidean", p=None):
        if metric == "euclidean":
            return _torch.cdist(x, y)
        if metric == "sqeuclidean":
            return _torch.cdist(x, y) ** 2
        if metric == "minkowski":
            return _torch.cdist(x, y, p=p)
        raise ValueError(f"Metric {metric} not implemented in PyTorch backend.")

    @staticmethod
    def copy(x):
        return x.clone()

    @staticmethod
    def from_numpy(x):
        return _torch.from_numpy(x)

    @staticmethod
    def iscomplex(x):
        if isinstance(x, complex):
            return True
        return x.dtype.is_complex

    @staticmethod
    def is_float(x):
        if isinstance(x, float):
            return True
        return x.dtype.is_floating_point

    @staticmethod
    def is_float32(x):
        return isinstance(x, _torch.float32)

    @staticmethod
    def is_float64(x):
        return isinstance(x, _torch.float64)

    @staticmethod
    def ndim(x):
        return x.dim()

    @staticmethod
    def pairwise_distances(X, Y=None, metric="euclidean"):
        if Y is None:
            Y = X
        if metric == "euclidean":
            return _torch.cdist(X, Y)
        if metric == "sqeuclidean":
            return _torch.cdist(X, Y) ** 2
        if callable(metric):
            distance_matrix = _torch.zeros(X.shape[0], Y.shape[0])
            for i in range(X.shape[0]):
                for j in range(Y.shape[0]):
                    distance_matrix[i, j] = metric(X[i, ...], Y[j, ...])
            return distance_matrix
        raise ValueError(f"Metric {metric} not implemented in PyTorch backend.")

    @staticmethod
    def pdist(x, metric="euclidean", p=None):
        if metric == "euclidean":
            return _torch.pdist(x)
        if metric == "sqeuclidean":
            return _torch.pdist(x) ** 2
        if metric == "minkowski":
            return _torch.pdist(x, p=p)
        raise ValueError(f"Metric {metric} not implemented in PyTorch backend.")

    def shape(self, data):
        if not self.is_array(data):
            data = self.array(data)
        return tuple(_torch.Tensor.size(data))

    def sqrt(self, x, out=None):
        if not self.is_array(x):
            x = self.array(x)
        return _torch.sqrt(x, out=out)

    @staticmethod
    def to_numpy(x):
        return x.detach().cpu().numpy()

    @staticmethod
    def tril(mat, k=0):
        return _torch.tril(mat, diagonal=k)

    @staticmethod
    def tril_indices(n, k=0, m=None):
        if m is None:
            m = n
        x = _torch.tril_indices(row=n, col=m, offset=k)
        return x[0], x[1]

    @staticmethod
    def triu(mat, k=0):
        return _torch.triu(mat, diagonal=k)

    @staticmethod
    def triu_indices(n, k=0, m=None):
        if m is None:
            m = n
        x = _torch.triu_indices(row=n, col=m, offset=k)
        return x[0], x[1]

class NumPyBackend(object):
    """Class for the Numpy  backend."""

    def __init__(self):
        self.backend_string = "numpy"

        self.linalg = NumPyLinalg()
        self.random = NumPyRandom()
        self.testing = NumPyTesting()

        self.int8 = _np.int8
        self.int16 = _np.int16
        self.int32 = _np.int32
        self.int64 = _np.int64
        self.float32 = _np.float32
        self.float64 = _np.float64
        self.complex64 = _np.complex64
        self.complex128 = _np.complex128

        self.abs = _np.abs
        self.all = _np.all
        self.any = _np.any
        self.arange = _np.arange
        self.argmax = _np.argmax
        self.argmin = _np.argmin
        self.array = _np.array
        self.cdist = cdist
        self.ceil = _np.ceil
        self.dbl_max = _np.finfo("double").max
        self.diag = _np.diag
        self.empty = _np.empty
        self.exp = _np.exp
        self.eye = _np.eye
        self.floor = _np.floor
        self.full = _np.full
        self.hstack = _np.hstack
        self.inf = _np.inf
        self.iscomplex = _np.iscomplex
        self.isfinite = _np.isfinite
        self.isnan = _np.isnan
        self.log = _np.log
        self.max = _np.max
        self.mean = _np.mean
        self.median = _np.median
        self.min = _np.min
        self.nan = _np.nan
        self.pairwise_distances = pairwise_distances
        self.pairwise_euclidean_distances = euclidean_distances
        self.pdist = pdist
        self.reshape = _np.reshape
        self.round = _np.round
        self.shape = _np.shape
        self.sqrt = _np.sqrt
        self.sum = _np.sum
        self.tril = _np.tril
        self.tril_indices = _np.tril_indices
        self.triu = _np.triu
        self.triu_indices = _np.triu_indices
        self.vstack = _np.vstack
        self.zeros = _np.zeros
        self.zeros_like = _np.zeros_like

    @staticmethod
    def belongs_to_backend(x):
        return "numpy" in f"{type(x)}".lower()

    @staticmethod
    def cast(x, dtype):
        return x.astype(dtype)

    @staticmethod
    def copy(x):
        return x.copy()

    @staticmethod
    def from_numpy(x):
        return x

    @staticmethod
    def is_array(x):
        return type(x) is _np.ndarray

    @staticmethod
    def is_float(x):
        return isinstance(x, (_np.floating, float))

    @staticmethod
    def is_float32(x):
        return isinstance(x, _np.float32)

    @staticmethod
    def is_float64(x):
        return isinstance(x, _np.float64)

    @staticmethod
    def ndim(x):
        return x.ndim

    @staticmethod
    def to_numpy(x):
        return x


class NumPyLinalg:
    def __init__(self):
        self.inv = _np.linalg.inv
        self.norm = _np.linalg.norm


class NumPyRandom:
    def __init__(self):
        self.rand = _np.random.rand
        self.randint = _np.random.randint
        self.randn = _np.random.randn


class NumPyTesting:
    def __init__(self):
        self.assert_allclose = _np.testing.assert_allclose
        self.assert_equal = _np.testing.assert_equal



def select_backend(data):
    """Select backend.

    Parameter
    ---------
    data : array-like or string or None
        Indicates the backend to choose.
        Optional, default equals None.

    Returns
    -------
    backend : class
        The backend class.
        If data is a Numpy array or data equals 'numpy' or data is None,
        backend equals NumpyBackend().
        If data is a PyTorch array or data equals 'pytorch',
        backend equals PytorchBackend().
    """
    if "torch" in f"{type(data)}" or "torch" in f"{data}".lower():
        return PyTorchBackend()
    return NumPyBackend()

class Backend(object):
    """Class for the  backend.

    Parameter
    ---------
    data : array-like or string or None
        Indicates the backend to choose.
        If data is a Numpy array or data equals 'numpy' or data is None,
        self.backend is set to NumpyBackend().
        If data is a PyTorch array or data equals 'pytorch',
        self.backend is set to PytorchBackend().
        Optional, default equals None.
    """

    def __init__(self, data=None):
        self.backend = select_backend(data)

        for element in dir(self.backend):
            if "__" not in element:
                setattr(self, element, getattr(self.backend, element))

        self.is_numpy = self.backend_string == "numpy"
        self.is_pytorch = self.backend_string == "pytorch"

    def get_backend(self):
        return self.backend

    def set_backend(self, data=None):
        self.backend = select_backend(data)



def instantiate_backend(*args):
    """Select backend.

    Parameter
    ---------
    *args : Input arguments can be Backend instance or string or array or None
        Arguments used to define the backend instance.

    Returns
    -------
    backend : Backend instance
        The backend instance.
    """
    for arg in args:
        if isinstance(arg, Backend):
            return arg
        if "numpy" in f"{type(arg)}" or "numpy" in f"{arg}".lower():
            return Backend("numpy")
        if "torch" in f"{type(arg)}" or "torch" in f"{arg}".lower():
            return Backend("pytorch")
    return Backend("numpy")



def to_time_series(ts, remove_nans=False, be=None):
    """Transforms a time series so that it fits the format used in ``tslearn``
    models.

    Parameters
    ----------
    ts : array-like, shape=(sz, d) or (sz,)
        The time series to be transformed.
        If shape is (sz,), the time series is assumed to be univariate.
    remove_nans : bool (default: False)
        Whether trailing NaNs at the end of the time series should be removed
        or not
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.

    Returns
    -------
    ts_out : array-like, shape=(sz, d)
        The transformed time series. This is always guaraneteed to be a new
        time series and never just a view into the old one.

    Examples
    --------
    >>> to_time_series([1, 2])
    array([[1.],
           [2.]])
    >>> to_time_series([1, 2, numpy.nan])
    array([[ 1.],
           [ 2.],
           [nan]])
    >>> to_time_series([1, 2, numpy.nan], remove_nans=True)
    array([[1.],
           [2.]])

    See Also
    --------
    to_time_series_dataset : Transforms a dataset of time series
    """
    be = instantiate_backend(be, ts)
    ts_out = be.array(ts)
    if ts_out.ndim <= 1:
        ts_out = be.reshape(ts_out, (-1, 1))
    if not be.is_float(ts_out):
        ts_out = be.cast(ts_out, dtype=float)
    if remove_nans:
        ts_out = ts_out[: ts_size(ts_out, be=be)]
    return ts_out



@njit(fastmath=True)
def normalized_cc(s1, s2, norm1=-1.0, norm2=-1.0):
    """Normalize cc.

    Parameters
    ----------
    s1 : array-like, shape=(sz, d), dtype=float64
        A time series.
    s2 : array-like, shape=(sz, d), dtype=float64
        Another time series.
    norm1 : float64, default=-1.0
    norm2 : float64, default=-1.0

    Returns
    -------
    norm_cc : array-like, shape=(2 * sz - 1), dtype=float64
    """
    assert s1.shape[1] == s2.shape[1]
    sz = s1.shape[0]
    n_bits = 1 + int(np.log2(2 * sz - 1))
    fft_sz = 2**n_bits

    if norm1 < 0.0:
        norm1 = np.linalg.norm(s1)
    if norm2 < 0.0:
        norm2 = np.linalg.norm(s2)

    denom = norm1 * norm2
    if denom < 1e-9:  # To avoid NaNs
        denom = np.inf

    with objmode(cc="float64[:, :]"):
        cc = np.real(
            np.fft.ifft(
                np.fft.fft(s1, fft_sz, axis=0)
                * np.conj(np.fft.fft(s2, fft_sz, axis=0)),
                axis=0,
            )
        )
    cc = np.vstack((cc[-(sz - 1) :], cc[:sz]))
    norm_cc = np.real(cc).sum(axis=-1) / denom
    return norm_cc


@njit(parallel=True, fastmath=True)
def y_shifted_sbd_vec(ref_ts, dataset, norm_ref, norms_dataset):
    """Shift a time series dataset w.r.t. a time series of reference.

    Parameters
    ----------
    ref_ts : array-like, shape=(sz, d), dtype=float64
        Time series of reference.
    dataset : array-like, shape=(n_ts, sz, d), dtype=float64
        Time series dataset.
    norm_ref : float64
    norms_dataset : array-like, shape=(n_ts,), dtype=float64
        Norms of the time series dataset.

    Returns
    -------
    dataset_shifted : array-like, shape=(n_ts, sz, d), dtype=float64
        Shifted dataset.
    """
    n_ts = dataset.shape[0]
    sz = dataset.shape[1]
    d = dataset.shape[2]
    assert sz == ref_ts.shape[0] and d == ref_ts.shape[1]
    dataset_shifted = np.zeros((n_ts, sz, d))

    if norm_ref < 0:
        norm_ref = np.linalg.norm(ref_ts)
    if (norms_dataset < 0.0).any():
        for i_ts in prange(n_ts):
            norms_dataset[i_ts] = np.linalg.norm(dataset[i_ts, ...])

    for i in prange(n_ts):
        cc = normalized_cc(ref_ts, dataset[i], norm1=norm_ref, norm2=norms_dataset[i])
        idx = np.argmax(cc)
        shift = idx - sz
        if shift > 0:
            dataset_shifted[i, shift:] = dataset[i, :-shift, :]
        elif shift < 0:
            dataset_shifted[i, :shift] = dataset[i, -shift:, :]
        else:
            dataset_shifted[i] = dataset[i]

    return dataset_shifted

def ts_size(ts, be=None):
    """Returns actual time series size.

    Final timesteps that have `NaN` values for all dimensions will be removed
    from the count. Infinity and negative infinity ar considered valid time
    series values.

    Parameters
    ----------
    ts : array-like
        A time series.
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.

    Returns
    -------
    int
        Actual size of the time series.

    Examples
    --------
    >>> ts_size([1, 2, 3, numpy.nan])
    3
    >>> ts_size([1, numpy.nan])
    1
    >>> ts_size([numpy.nan])
    0
    >>> ts_size([[1, 2],
    ...          [2, 3],
    ...          [3, 4],
    ...          [numpy.nan, 2],
    ...          [numpy.nan, numpy.nan]])
    4
    >>> ts_size([numpy.nan, 3, numpy.inf, numpy.nan])
    3
    """
    be = instantiate_backend(be, ts)
    ts_ = to_time_series(ts, be=be)
    sz = be.shape(ts_)[0]
    while sz > 0 and be.all(be.isnan(ts_[sz - 1])):
        sz -= 1
    return sz


def to_time_series_dataset(dataset, dtype=float, be=None):
    """Transforms a time series dataset so that it fits the format used in
    ``tslearn`` models.

    Parameters
    ----------
    dataset : array-like, shape=(n_ts, sz, d) or (n_ts, sz) or (sz,)
        The dataset of time series to be transformed. A single time series will
        be automatically wrapped into a dataset with a single entry.
    dtype : data type (default: float)
        Data type for the returned dataset.

    Returns
    -------
    dataset_out : array-like, shape=(n_ts, sz, d)
        The transformed dataset of time series.

    Examples
    --------
    >>> to_time_series_dataset([[1, 2]])
    array([[[1.],
            [2.]]])
    >>> to_time_series_dataset([1, 2])
    array([[[1.],
            [2.]]])
    >>> to_time_series_dataset([[1, 2], [1, 4, 3]])
    array([[[ 1.],
            [ 2.],
            [nan]],
    <BLANKLINE>
           [[ 1.],
            [ 4.],
            [ 3.]]])
    >>> to_time_series_dataset([]).shape
    (0, 0, 0)

    See Also
    --------
    to_time_series : Transforms a single time series
    """
    be = instantiate_backend(be, dataset)

    try:
        import pandas as pd

        if isinstance(dataset, pd.DataFrame):
            return to_time_series_dataset(be.array(dataset), be=be)
    except ImportError:
        pass
    if isinstance(dataset, NotAnArray):  # Patch to pass sklearn tests
        return to_time_series_dataset(be.array(dataset), be=be)
    if len(dataset) == 0:
        return be.zeros((0, 0, 0))
    if be.ndim(be.array(dataset[0])) == 0:
        dataset = [dataset]
    n_ts = len(dataset)
    max_sz = max(
        [ts_size(to_time_series(ts, remove_nans=True, be=be)) for ts in dataset]
    )
    d = be.shape(to_time_series(dataset[0], be=be))[1]
    dataset_out = be.zeros((n_ts, max_sz, d), dtype=dtype) + be.nan
    for i in range(n_ts):
        ts = to_time_series(dataset[i], remove_nans=True, be=be)
        dataset_out[i, : ts.shape[0]] = ts
    return be.cast(dataset_out, dtype=dtype)


@njit(parallel=True, fastmath=True)
def cdist_normalized_cc(dataset1, dataset2, norms1, norms2, self_similarity):
    """Compute the distance matrix between two time series dataset.

    Parameters
    ----------
    dataset1 : array-like, shape=(n_ts1, sz, d), dtype=float64
        A dataset of time series.
    dataset2 : array-like, shape=(n_ts2, sz, d), dtype=float64
        Another dataset of time series.
    norms1 : array-like, shape=(n_ts1,), dtype=float64
    norms2 : array-like, shape=(n_ts2,), dtype=float64
    self_similarity : bool

    Returns
    -------
    dists : array-like, shape=(n_ts1, n_ts2), dtype=float64
    """
    n_ts1, sz, d = dataset1.shape
    n_ts2 = dataset2.shape[0]
    assert d == dataset2.shape[2]
    dists = np.zeros((n_ts1, n_ts2))

    if (norms1 < 0.0).any():
        for i_ts1 in prange(n_ts1):
            norms1[i_ts1] = np.linalg.norm(dataset1[i_ts1, ...])
    if (norms2 < 0.0).any():
        for i_ts2 in prange(n_ts2):
            norms2[i_ts2] = np.linalg.norm(dataset2[i_ts2, ...])
    if self_similarity:
        for i in prange(1, n_ts1):
            for j in range(i):
                dists[i, j] = normalized_cc(
                    dataset1[i], dataset2[j], norm1=norms1[i], norm2=norms2[j]
                ).max()
        dists += dists.T
    else:
        for i in prange(n_ts1):
            for j in range(n_ts2):
                dists[i, j] = normalized_cc(
                    dataset1[i], dataset2[j], norm1=norms1[i], norm2=norms2[j]
                ).max()
    return dists