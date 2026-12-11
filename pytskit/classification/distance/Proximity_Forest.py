# Adapted from sktime Proximity Forest time series classifier
# https://github.com/sktime/sktime/blob/main/sktime/classification/distance_based/_proximity_forest.py

import math
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.preprocessing import normalize
from sklearn.utils import check_random_state
from pytskit.classification.classifier import TimeSeriesClassifier
from numba import njit



def _convert_nested_univ_to_1d_numpy(x):
    """Convert a "nested-univariate" series (list or 1D array) into a 1D numpy array."""
    if isinstance(x, pd.Series):
        # if x is a pandas Series of length 1
        x = x.to_numpy()
    if isinstance(x, list):
        x = np.array(x)
    return x

@njit(cache=True)
def dtw_distance_numba(X, Y, max_warp):
    n, m = len(X), len(Y)
    dtw_mat = np.full((n+1, m+1), np.inf)
    dtw_mat[0, 0] = 0.0
    for i in range(1, n+1):
        start_j = max(1, i - max_warp)
        end_j = min(m, i + max_warp)
        for j in range(start_j, end_j+1):
            cost = (X[i-1] - Y[j-1])**2
            dtw_mat[i, j] = cost + min(
                dtw_mat[i-1, j], dtw_mat[i, j-1], dtw_mat[i-1, j-1]
            )
    return math.sqrt(dtw_mat[n, m])

def dtw_distance(instance_a, instance_b, window=None):
    X = np.asarray(instance_a.iloc[0], dtype=np.float64)
    Y = np.asarray(instance_b.iloc[0], dtype=np.float64)
    n, m = len(X), len(Y)
    max_warp = int(max(n, m) * window) if window else max(n, m)
    return dtw_distance_numba(X, Y, max_warp)


@njit(cache=True)
def erp_distance_numba(X, Y, g, band_size):
    n, m = len(X), len(Y)
    dp = np.full((n+1, m+1), np.inf)
    dp[0, 0] = 0.0
    for i in range(1, n+1):
        dp[i, 0] = dp[i-1, 0] + (X[i-1] - g)**2
    for j in range(1, m+1):
        dp[0, j] = dp[0, j-1] + (Y[j-1] - g)**2
    for i in range(1, n+1):
        start_j = max(1, i - band_size)
        end_j = min(m, i + band_size)
        for j in range(start_j, end_j + 1):
            cost = (X[i-1] - Y[j-1])**2
            dp[i, j] = min(
                dp[i-1, j-1] + cost,
                dp[i-1, j] + (X[i-1] - g)**2,
                dp[i, j-1] + (Y[j-1] - g)**2,
            )
    return math.sqrt(dp[n, m])

def erp_distance(instance_a, instance_b, g=0.0, band_size=None, dim_to_use=0):
    X = np.asarray(instance_a.iloc[0], dtype=np.float64)
    Y = np.asarray(instance_b.iloc[0], dtype=np.float64)
    n, m = len(X), len(Y)
    max_band = max(n, m) if band_size is None else band_size
    return erp_distance_numba(X, Y, g, max_band)

def erp_distance(instance_a, instance_b, g=0.0, band_size=None, dim_to_use=0):
    X = np.asarray(instance_a.iloc[0], dtype=np.float64)
    Y = np.asarray(instance_b.iloc[0], dtype=np.float64)
    n, m = len(X), len(Y)
    max_band = max(n, m) if band_size is None else band_size
    return erp_distance_numba(X, Y, g, max_band)



@njit(cache=True)
def lcss_distance_numba(X, Y, epsilon, delta):
    n, m = len(X), len(Y)
    dp = np.zeros((n+1, m+1), dtype=np.int32)
    for i in range(1, n+1):
        start_j = max(1, i - delta)
        end_j = min(m, i + delta)
        for j in range(start_j, end_j + 1):
            if abs(X[i-1] - Y[j-1]) <= epsilon:
                dp[i, j] = dp[i-1, j-1] + 1
            else:
                dp[i, j] = max(dp[i-1, j], dp[i, j-1])
    return float((n + m) - 2 * dp[n, m])

def lcss_distance(instance_a, instance_b, epsilon=1.0, delta=None, dim_to_use=0):
    X = np.asarray(instance_a.iloc[0], dtype=np.float64)
    Y = np.asarray(instance_b.iloc[0], dtype=np.float64)
    n, m = len(X), len(Y)
    max_delta = max(n, m) if delta is None else delta
    return lcss_distance_numba(X, Y, epsilon, max_delta)


@njit(cache=True)
def msm_cost_numba(x, x_prev, y, c):
    if (x <= y <= x_prev) or (x_prev <= y <= x):
        return c
    else:
        return c + min(abs(y - x), abs(y - x_prev))

@njit(cache=True)
def msm_distance_numba(X, Y, c):
    n, m = len(X), len(Y)
    dp = np.full((n+1, m+1), np.inf)
    dp[0, 0] = 0.0
    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = abs(X[i-1] - Y[j-1])
            dp[i, j] = min(
                dp[i-1, j-1] + cost,
                dp[i-1, j] + msm_cost_numba(X[i-1], X[i-2] if i > 1 else X[i-1], Y[j-1], c),
                dp[i, j-1] + msm_cost_numba(Y[j-1], X[i-1], Y[j-2] if j > 1 else Y[j-1], c),
            )
    return dp[n, m]
def msm_distance(instance_a, instance_b, c=1.0, dim_to_use=0):
    X = np.asarray(instance_a.iloc[0], dtype=np.float64)
    Y = np.asarray(instance_b.iloc[0], dtype=np.float64)
    return msm_distance_numba(X, Y, c)


@njit(cache=True)
def wdtw_distance_numba(X, Y, g):
    n, m = len(X), len(Y)
    dp = np.full((n+1, m+1), np.inf)
    dp[0, 0] = 0.0

    def logistic_weight(i, j):
        return 1.0 / (1.0 + math.exp(-g * (abs(i - j) - (n / 2.0))))

    for i in range(1, n+1):
        for j in range(1, m+1):
            w = logistic_weight(i, j)
            cost = w * (X[i-1] - Y[j-1])**2
            dp[i, j] = cost + min(dp[i-1, j], dp[i, j-1], dp[i-1, j-1])

    return math.sqrt(dp[n, m])
def wdtw_distance(instance_a, instance_b, g=0.0):
    X = np.asarray(instance_a.iloc[0], dtype=np.float64)
    Y = np.asarray(instance_b.iloc[0], dtype=np.float64)
    return wdtw_distance_numba(X, Y, g)



def convert_to_numpyflat(instance):
    """
    Converts a nested-univariate representation to a numpyflat representation.
    Assumes the input instance is a list of lists (nested representation).
    """
    return np.array([np.array(series) for series in instance])

def numba_wrapper(distance_measure):
    """Wrap a distance measure with numpy conversion.

    This matches the usage pattern in your code, i.e. 
    `distance(instance_a, instance_b, **params)`.
    """
    def distance(instance_a, instance_b, **params):
        # just flatten dimension=1 if needed
        instance_a = convert_to_numpyflat(instance_a)
        instance_b = convert_to_numpyflat(instance_b)
        # for univariate, we just take instance_a[0], instance_b[0]
        return distance_measure(instance_a[0], instance_b[0], **params)
    return distance_measure
    #return distance


class _CachedTransformer:
    """Transformer container.

    Transforms data and adds the transformed version to a cache. If the
    transformation is called again on already seen data the data is
    fetched from the cache rather than performing the expensive transformation.

    Parameters
    ----------
    transformer: the transformer to transform uncached data

    Attributes
    ----------
    cache       : location to store transforms seen before for fast look up
    """

    def __init__(self, transformer):
        self.cache = {}
        self.transformer = transformer

    def clear(self):
        """Clear the cache."""
        self.cache = {}

    def transform(self, X, y=None):
        """Fit transformer, creating a cache for transformation.

        Parameters
        ----------
        X : pandas DataFrame of shape [n_instances, n_features]
            Input data
        y : pandas Series, shape (n_instances), optional
            Targets for supervised learning.

        Returns
        -------
        cached_instances.
        """
        # for each instance, get transformed instance from cache or
        # transform and add to cache
        cached_instances = {}
        uncached_indices = []
        for index in X.index.values:
            try:
                cached_instances[index] = self.cache[index]
            except Exception:
                uncached_indices.append(index)
        if len(uncached_indices) > 0:
            uncached_instances = X.loc[uncached_indices, :]
            transformed_uncached_instances = self.transformer.fit_transform(
                uncached_instances
            )
            transformed_uncached_instances.index = uncached_instances.index
            transformed_uncached_instances = transformed_uncached_instances.to_dict(
                "index"
            )
            self.cache.update(transformed_uncached_instances)
            cached_instances.update(transformed_uncached_instances)
        cached_instances = pd.DataFrame.from_dict(cached_instances, orient="index")
        return cached_instances

    def __str__(self):
        """Return the transformer string."""
        return self.transformer.__str__()


def _derivative_distance(distance_measure, transformer):
    """Take derivative before conducting distance measure.

    Parameters
    ----------
    distance_measure: the distance measure to use
    transformer: the transformer to use

    Return
    ------
    a distance measure function with built-in transformation
    """
    def distance(instance_a, instance_b, **params):
        df = pd.DataFrame([instance_a, instance_b])
        df = transformer.transform(X=df)
        instance_a = df.iloc[0, :]
        instance_b = df.iloc[1, :]
        return distance_measure(instance_a, instance_b, **params)

    return distance


def distance_predefined_params(distance_measure, **params):
    """Conduct distance measurement with a predefined set of parameters.

    Parameters
    ----------
    distance_measure: callable
        A callable distance measure function to use.
    params: dict
        The parameters to use in the distance measure

    Returns
    -------
    ret: callable
        A distance measure with no parameters
    """
    def distance(instance_a, instance_b):
        return distance_measure(instance_a, instance_b, **params)
    return distance


def dtw_distance_measure_getter(X):
    return {
        "distance_measure": [dtw_distance],
        "window": stats.uniform(0, 0.25),
    }

def msm_distance_measure_getter(X):
    n_dimensions = 1
    return {
        "distance_measure": [msm_distance],
        "dim_to_use": stats.randint(low=0, high=n_dimensions),
        "c": [
            0.01, 0.01375, 0.0175, 0.02125, 0.025, 0.02875, 0.0325, 0.03625, 0.04,
            0.04375, 0.0475, 0.05125, 0.055, 0.05875, 0.0625, 0.06625, 0.07,
            0.07375, 0.0775, 0.08125, 0.085, 0.08875, 0.0925, 0.09625, 0.1,
            0.136, 0.172, 0.208, 0.244, 0.28, 0.316, 0.352, 0.388, 0.424, 0.46,
            0.496, 0.532, 0.568, 0.604, 0.64, 0.676, 0.712, 0.748, 0.784, 0.82,
            0.856, 0.892, 0.928, 0.964, 1.0,
            1.36, 1.72, 2.08, 2.44, 2.8, 3.16, 3.52, 3.88, 4.24, 4.6, 4.96, 5.32,
            5.68, 6.04, 6.4, 6.76, 7.12, 7.48, 7.84, 8.2, 8.56, 8.92, 9.28,
            9.64, 10.0, 13.6, 17.2, 20.8, 24.4, 28, 31.6, 35.2, 38.8, 42.4,
            46, 49.6, 53.2, 56.8, 60.4, 64, 67.6, 71.2, 74.8, 78.4, 82,
            85.6, 89.2, 92.8, 96.4, 100.0,
        ],
    }

def erp_distance_measure_getter(X):
    stdp = _stdp(X)
    instance_length = _max_instance_length(X)
    max_raw_warping_window = int(np.floor((instance_length + 1) / 4))
    n_dimensions = 1
    return {
        "distance_measure": [erp_distance],
        "dim_to_use": stats.randint(low=0, high=n_dimensions),
        "g": stats.uniform(0.2 * stdp, 0.8 * stdp - 0.2 * stdp),
        "band_size": stats.randint(low=0, high=max_raw_warping_window + 1),
    }

def lcss_distance_measure_getter(X):
    stdp = _stdp(X)
    instance_length = _max_instance_length(X)
    max_raw_warping_window = int(np.floor((instance_length + 1) / 4))
    n_dimensions = 1
    return {
        "distance_measure": [lcss_distance],
        "dim_to_use": stats.randint(low=0, high=n_dimensions),
        "epsilon": stats.uniform(0.2 * stdp, stdp - 0.2 * stdp),
        "delta": stats.randint(low=0, high=max_raw_warping_window + 1),
    }

def wdtw_distance_measure_getter(X):
    return {
        "distance_measure": [wdtw_distance],
        "g": stats.uniform(0, 1),
    }

def euclidean_distance_measure_getter(X):
    # Euclidean is a special case of DTW with window=0
    return {
        "distance_measure": [dtw_distance],
        "window": [0],
    }



def setup_wddtw_distance_measure_getter(transformer):
    def getter(X):
        return {
            "distance_measure": [
                _derivative_distance(wdtw_distance, transformer)
            ],
            "g": stats.uniform(0, 1),
        }
    return getter



def setup_ddtw_distance_measure_getter(transformer):
    def getter(X):
        return {
            "distance_measure": [
                _derivative_distance(dtw_distance, transformer)
            ],
            "window": stats.uniform(0, 0.25),
        }
    return getter



class DerivativeSlopeTransformer:
    """Placeholder for a derivative slope transform, for demonstration."""
    def fit_transform(self, X, y=None):
        # simplistic approach: differencing
        out = X.copy(deep=True)
        for idx in out.index:
            for col in out.columns:
                arr = np.array(out.at[idx, col])
                if len(arr) > 1:
                    diffed = np.diff(arr)
                else:
                    diffed = arr  # if only one point
                out.at[idx, col] = diffed
        return out


# Create a single shared instance of the derivative-caching transformer:
TRANSFORMER = _CachedTransformer(DerivativeSlopeTransformer())

DISTANCE_MEASURE_GETTERS = {
    "euclidean": euclidean_distance_measure_getter,
    "dtw": dtw_distance_measure_getter,
    "ddtw": setup_ddtw_distance_measure_getter(TRANSFORMER),
    "wdtw": wdtw_distance_measure_getter,
    "wddtw": setup_wddtw_distance_measure_getter(TRANSFORMER),
    "msm": msm_distance_measure_getter,
    "lcss": lcss_distance_measure_getter,
    "erp": erp_distance_measure_getter,
}



def pure(y):
    """Test whether a set of class labels are pure (i.e. all the same)."""
    unique_class_labels = np.unique(np.array(y))
    return len(unique_class_labels) <= 1


def gini_gain(y, y_subs):
    """Get gini score of a split, i.e. the gain from parent to children."""
    y = np.array(y)
    parent_n_instances = y.shape[0]
    if parent_n_instances == 0:
        for child in y_subs:
            if len(child) > 0:
                raise ValueError("children populated but parent empty")
        return 0.5
    score = gini(y)
    for child_class_labels in y_subs:
        if len(child_class_labels) > 0:
            child_score = gini(child_class_labels)
            child_size = len(child_class_labels)
            child_score *= child_size / parent_n_instances
            score -= child_score
    return score


def gini(y):
    y = np.array(y)
    n_instances = y.shape[0]
    if n_instances > 0:
        _, class_counts = np.unique(y, return_counts=True)
        class_counts = class_counts / n_instances
        return 1 - np.sum(np.power(class_counts, 2))
    else:
        raise ValueError(" y empty")


def pick_rand_param_perm_from_dict(param_pool, random_state):
    """Pick a parameter permutation from param_pool (list/ distribution)."""
    param_perm = {}
    for param_name, param_values in param_pool.items():
        if isinstance(param_values, list):
            param_value = param_values[random_state.randint(len(param_values))]
        elif hasattr(param_values, "rvs"):
            param_value = param_values.rvs(random_state=random_state)
        else:
            raise Exception("unknown type of parameter pool")
        param_perm[param_name] = param_value
    return param_perm


def pick_rand_param_perm_from_list(params, random_state):
    param_pool = random_state.choice(params)
    return pick_rand_param_perm_from_dict(param_pool, random_state)


class ProximityStump(TimeSeriesClassifier):
    """Proximity Stump class."""

    _tags = {
        "authors": ["goastler", "moradabaz"],
        "maintainers": ["goastler", "moradabaz"],
        "capability:multithreading": True,
        "X_inner_mtype": "nested_univ",
    }

    def __init__(
        self,
        random_state=None,
        distance_measure=None,
        verbosity=0,
        n_jobs=1,
    ):
        self.random_state = random_state
        self.distance_measure = distance_measure
        self.verbosity = verbosity
        self.n_jobs = n_jobs

        # set in fit
        self.label_encoder = None
        self.y_exemplar = None
        self.X_exemplar = None
        self.X_branches = None
        self.y_branches = None
        self.X = None
        self.y = None
        self.entropy = None
        self._random_object = None

    def pick_distance_measure(self):
        random_state = check_random_state(self.random_state)
        if self.distance_measure is None:
            distance_measure_getter = random_state.choice(
                list(DISTANCE_MEASURE_GETTERS.values())
            )
        else:
            distance_measure_getter = DISTANCE_MEASURE_GETTERS[self.distance_measure]
        distance_measure_perm = distance_measure_getter(self.X)
        param_perm = pick_rand_param_perm_from_dict(distance_measure_perm, random_state)
        distance_measure = param_perm.pop("distance_measure")
        return distance_predefined_params(distance_measure, **param_perm)

    @staticmethod
    def _distance_to_exemplars_inst(exemplars, instance, distance_measure):
        n_exemplars = len(exemplars)
        distances = np.empty(n_exemplars)
        min_distance = math.inf
        for exemplar_index in range(n_exemplars):
            exemplar = exemplars[exemplar_index]
            if exemplar.name == instance.name:
                distance = 0
            else:
                distance = distance_measure(instance, exemplar)
            if distance < min_distance:
                min_distance = distance
            distances[exemplar_index] = distance
        return distances

    def get_exemplars(self):
        unique_class_labels = np.unique(self.y)
        n_unique_class_labels = len(unique_class_labels)
        chosen_instances = [None] * n_unique_class_labels
        for class_label_index in range(n_unique_class_labels):
            class_label = unique_class_labels[class_label_index]
            indices = np.argwhere(self.y == class_label)
            indices = np.ravel(indices)
            index = self._random_object.choice(indices)
            instance = self.X.iloc[index, :]
            chosen_instances[class_label_index] = instance
        return chosen_instances, unique_class_labels

    def _distance_measure(self):
        return self.pick_distance_measure()

    def distance_to_exemplars(self, X):
        if self.n_jobs > 1:
            parallel = Parallel(self.n_jobs)
            distances = parallel(
                delayed(self._distance_to_exemplars_inst)(
                    self.X_exemplar, X.iloc[index, :], self._distance_measure()
                )
                for index in range(X.shape[0])
            )
        else:
            distances = [
                self._distance_to_exemplars_inst(
                    self.X_exemplar, X.iloc[index, :], self._distance_measure()
                )
                for index in range(X.shape[0])
            ]
        distances = np.nan_to_num(np.vstack(np.array(distances)))
        return distances

    def fit(self, X, y):
        self.X = _positive_dataframe_indices(X)
        self._random_object = check_random_state(self.random_state)
        self.y = y
        self.X_exemplar, self.y_exemplar = self.get_exemplars()
        return self

    def find_closest_exemplar_indices(self, X):
        n_instances = X.shape[0]
        distances = self.distance_to_exemplars(X)
        indices = np.empty(X.shape[0], dtype=int)
        for index in range(n_instances):
            exemplar_distances = distances[index]
            closest_exemplar_index = _arg_min(exemplar_distances, self._random_object)
            indices[index] = closest_exemplar_index
        return indices

    def grow(self):
        n_exemplars = len(self.y_exemplar)
        indices = self.find_closest_exemplar_indices(self.X)
        self.X_branches = [None] * n_exemplars
        self.y_branches = [None] * n_exemplars
        for index in range(n_exemplars):
            instance_indices = np.argwhere(indices == index)
            instance_indices = np.ravel(instance_indices)
            self.X_branches[index] = self.X.iloc[instance_indices, :]
            y = np.take(self.y, instance_indices)
            self.y_branches[index] = y
        self.entropy = gini_gain(self.y, self.y_branches)
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = _negative_dataframe_indices(X)
        distances = self.distance_to_exemplars(X)
        ones = np.ones(distances.shape)
        distances = np.add(distances, ones)
        distributions = np.reciprocal(distances)
        normalize(distributions, copy=False, norm="l1")
        return distributions

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        params1 = {
            "random_state": 0,
        }
        params2 = {"random_state": 42, "distance_measure": "dtw"}
        return [params1, params2]


class ProximityTree(TimeSeriesClassifier):
    """A decision tree which uses distance measures to partition data."""

    _tags = {
        "authors": ["goastler", "moradabaz"],
        "maintainers": ["goastler", "moradabaz"],
        "capability:multithreading": True,
        "capability:predict_proba": True,
        "X_inner_mtype": "nested_univ",
    }

    def __init__(
        self,
        random_state=None,
        distance_measure=None,
        max_depth=math.inf,
        is_leaf=pure,
        verbosity=0,
        n_jobs=1,
        n_stump_evaluations=5,
    ):
        self.verbosity = verbosity
        self.n_stump_evaluations = n_stump_evaluations
        self.max_depth = max_depth
        self.random_state = random_state
        self.is_leaf = is_leaf
        self.distance_measure = distance_measure
        self.n_jobs = n_jobs
        self.depth = 0

        self.label_encoder = None
        self.stump = None
        self.branches = None
        self.X = None
        self.y = None
        self._random_object = None

    def pick_distance_measure(self):
        random_state = check_random_state(self.random_state)
        if self.distance_measure is None:
            distance_measure_getter = random_state.choice(
                list(DISTANCE_MEASURE_GETTERS.values())
            )
        else:
            distance_measure_getter = DISTANCE_MEASURE_GETTERS[self.distance_measure]
        distance_measure_perm = distance_measure_getter(self.X)
        param_perm = pick_rand_param_perm_from_dict(distance_measure_perm, random_state)
        distance_measure = param_perm.pop("distance_measure")
        return distance_predefined_params(distance_measure, **param_perm)

    def fit(self, X, y):
        self.X = _positive_dataframe_indices(X)
        self._random_object = check_random_state(self.random_state)
        self.y = y
        
        # Initialize number of classes
        self.n_classes_ = len(np.unique(y))
        
        # Initialize the class-to-index mapping
        self._class_dictionary = {label: idx for idx, label in enumerate(np.unique(y))}

        self.stump = self.find_stump()
        n_branches = len(self.stump.y_exemplar)
        self.branches = [None] * n_branches
        if self.depth < self.max_depth:
            for index in range(n_branches):
                sub_y = self.stump.y_branches[index]
                if not self.is_leaf(sub_y):
                    sub_tree = ProximityTree(
                        random_state=self.random_state,
                        distance_measure=self.distance_measure,
                        is_leaf=self.is_leaf,
                        verbosity=self.verbosity,
                        max_depth=self.max_depth,
                        n_jobs=self.n_jobs,
                        n_stump_evaluations=self.n_stump_evaluations,
                    )
                    sub_tree.label_encoder = self.label_encoder
                    sub_tree.depth = self.depth + 1
                    sub_X = self.stump.X_branches[index]
                    sub_tree.fit(sub_X, sub_y)
                    self.branches[index] = sub_tree

        return self
    
    def predict(self, X):
        """
        Predict the class labels for the given instances.
        
        Parameters
        ----------
        X : array-like or DataFrame
            The input data to classify.

        Returns
        -------
        np.ndarray
            Predicted class labels.
        """
        # Convert X to the correct format
        X = _negative_dataframe_indices(X)
        
        # Get class probabilities
        proba = self.predict_proba(X)
        
        # Get the index of the class with the highest probability
        class_indices = np.argmax(proba, axis=1)
        
        # Map indices to class labels
        class_labels = np.array(list(self._class_dictionary.keys()))[class_indices]

        return class_labels
    
    def predict_proba(self, X) -> np.ndarray:
        X = _negative_dataframe_indices(X)
        closest_exemplar_indices = self.stump.find_closest_exemplar_indices(X)
        distribution = np.full((X.shape[0], self.n_classes_), 0.0001)
        for index in range(len(self.branches)):
            indices = np.argwhere(closest_exemplar_indices == index)
            if indices.shape[0] > 0:
                indices = np.ravel(indices)
                sub_tree = self.branches[index]
                if sub_tree is None:
                    sub_distribution = np.full(
                        (1, self.n_classes_), np.finfo(float).eps
                    )
                    class_label = self.stump.y_exemplar[index]
                    sub_distribution[0][self._class_dictionary[class_label]] = 1
                else:
                    sub_X = X.iloc[indices, :]
                    sub_distribution = sub_tree.predict_proba(sub_X)
                if sub_distribution.shape[1] != self.n_classes_:
                    sub_distribution = np.zeros((1, self.n_classes_))
                np.add.at(distribution, indices, sub_distribution)
        normalize(distribution, copy=False, norm="l1")
        return distribution

    def find_stump(self):
        if self.n_stump_evaluations < 1:
            raise ValueError("n_stump_evaluations cannot be less than 1")
        stumps = []
        for _ in range(self.n_stump_evaluations):
            stump = ProximityStump(
                random_state=self.random_state,
                distance_measure=self.distance_measure,
                verbosity=self.verbosity,
                n_jobs=self.n_jobs,
            )
            stump.fit(self.X, self.y)
            stump.grow()
            stumps.append(stump)
        return _max(stumps, self._random_object, lambda stump: stump.entropy)

    def get_exemplars(self):
        unique_class_labels = np.unique(self.y)
        n_unique_class_labels = len(unique_class_labels)
        chosen_instances = [None] * n_unique_class_labels
        for class_label_index in range(n_unique_class_labels):
            class_label = unique_class_labels[class_label_index]
            indices = np.argwhere(self.y == class_label)
            indices = np.ravel(indices)
            index = self._random_object.choice(indices)
            instance = self.X.iloc[index, :]
            chosen_instances[class_label_index] = instance
        return chosen_instances, unique_class_labels

    def _distance_measure(self):
        return self.pick_distance_measure()

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        params1 = {"max_depth": 1, "n_stump_evaluations": 1}
        params2 = {"max_depth": 5, "n_stump_evaluations": 2, "distance_measure": "dtw"}
        return [params1, params2]


class ProximityForest(TimeSeriesClassifier):
    """
    Proximity Forest classifier for time series classification.

    Proximity Forest is an ensemble of Proximity Trees, where each tree
    partitions the space using randomly-sampled distance measures and
    exemplars. Each split uses a stochastic choice of distance function
    (e.g., DTW and variations) and parameters, and routing is based on
    proximity to exemplar instances.

    This implementation follows the sktime-style interface and is adapted
    to work within the pytskit classification framework. It supports
    multithreading, probability prediction, and custom distance measures.

    Parameters
    ----------
    random_state : int, RandomState instance or None, optional (default=None)
        Random seed or RandomState for reproducible tree construction and
        exemplar selection. If ``None``, the global NumPy random state is used.
    n_estimators : int, optional (default=100)
        Number of Proximity Trees in the forest.
    distance_measure : str or None, optional (default=None)
        Name of the distance measure to use. If ``None``, a distance measure
        and its hyperparameters are sampled at random from
        ``DISTANCE_MEASURE_GETTERS`` for each tree.
    verbosity : int, optional (default=0)
        Verbosity level. If > 0, prints progress messages during tree building.
    max_depth : int or float, optional (default=math.inf)
        Maximum depth of each Proximity Tree. If ``math.inf``, trees grow
        until stopping conditions (“is_leaf”) are met.
    is_leaf : callable, optional (default=pure)
        Stopping criterion function for tree leaves. Typically, this checks
        whether a node is “pure” or meets other termination conditions.
    n_jobs : int, optional (default=1)
        Number of parallel jobs used to fit trees and compute predictions.
        If ``n_jobs > 1``, trees are fitted in parallel using joblib.
    n_stump_evaluations : int, optional (default=5)
        Number of candidate splits (stumps) evaluated per node when building
        each Proximity Tree.

    Attributes
    ----------
    label_encoder : object or None
        Placeholder for potential label encoder usage. Not actively used in
        this implementation.
    trees : list[ProximityTree] or None
        List of fitted ProximityTree instances that make up the forest.
    X : pandas.DataFrame or None
        Training data stored in a DataFrame with positive indices
        (after ``_positive_dataframe_indices`` conversion).
    y : np.ndarray or None
        Array of training labels corresponding to rows of ``X``.
    _random_object : np.random.RandomState or None
        RandomState object used for all stochastic operations in the forest.
    _class_dictionary : dict
        Mapping from class labels to integer indices, built during ``fit``.
    """
    _tags = {
        "authors": ["goastler", "moradabaz"],
        "maintainers": ["goastler", "moradabaz"],
        "python_dependencies": "numba",
        "X_inner_mtype": "nested_univ",
        "capability:multithreading": True,
        "capability:predict_proba": True,
        "classifier_type": "distance",
    }

    def __init__(
        self,
        random_state=None,
        n_estimators=100,
        distance_measure=None,
        verbosity=0,
        max_depth=math.inf,
        is_leaf=pure,
        n_jobs=1,
        n_stump_evaluations=5,
    ):
        self.is_leaf = is_leaf
        self.verbosity = verbosity
        self.max_depth = max_depth
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.n_jobs = n_jobs
        self.n_stump_evaluations = n_stump_evaluations
        self.distance_measure = distance_measure

        self.label_encoder = None
        self.trees = None
        self.X = None
        self.y = None
        self._random_object = None

    def pick_distance_measure(self):
        random_state = check_random_state(self.random_state)
        if self.distance_measure is None:
            distance_measure_getter = random_state.choice(
                list(DISTANCE_MEASURE_GETTERS.values())
            )
        else:
            distance_measure_getter = DISTANCE_MEASURE_GETTERS[self.distance_measure]
        distance_measure_perm = distance_measure_getter(self.X)
        param_perm = pick_rand_param_perm_from_dict(distance_measure_perm, random_state)
        distance_measure = param_perm.pop("distance_measure")
        return distance_predefined_params(distance_measure, **param_perm)

    def _fit_tree(self, X, y, index, random_state):
        if self.verbosity > 0:
            print("tree " + str(index) + " building")
        tree = ProximityTree(
            random_state=random_state,
            verbosity=self.verbosity,
            distance_measure=self.distance_measure,
            max_depth=self.max_depth,
            is_leaf=self.is_leaf,
            n_jobs=1,
            n_stump_evaluations=self.n_stump_evaluations,
        )
        tree.fit(X, y)
        return tree

    def fit(self, X, y):
        """
        Fit the Proximity Forest classifier.
        
        Parameters
        ----------
        X : array-like or DataFrame

            The input data to fit.
        y : array-like
            The target labels.
        Returns
        -------
        self : ProximityForest
            Fitted classifier.
        """
        self.X = _positive_dataframe_indices(X)
        self._random_object = check_random_state(self.random_state)
        self.y = y
        
        # Initialize the class-to-index mapping
        self._class_dictionary = {label: idx for idx, label in enumerate(np.unique(y))}

        if self.n_jobs > 1:
            parallel = Parallel(self.n_jobs)
            self.trees = parallel(
                delayed(self._fit_tree)(
                    X, y, index, self._random_object.randint(0, self.n_estimators)
                )
                for index in range(self.n_estimators)
            )
        else:
            self.trees = [
                self._fit_tree(
                    X, y, index, self._random_object.randint(0, self.n_estimators)
                )
                for index in range(self.n_estimators)
            ]
        return self

    @staticmethod
    def _predict_proba_tree(X, tree):
        return tree.predict_proba(X)
    
    def predict(self, X):
        """
        Predict the class labels for the given instances.
        
        Parameters
        ----------
        X : array-like or DataFrame
            The input data to classify.

        Returns
        -------
        np.ndarray
            Predicted class labels.
        """
        # Convert X to the correct format
        X = _negative_dataframe_indices(X)
        
        # Get class probabilities
        proba = self.predict_proba(X)
        
        # Get the index of the class with the highest probability
        class_indices = np.argmax(proba, axis=1)
        
        # Map indices to class labels
        class_labels = np.array(list(self._class_dictionary.keys()))[class_indices]

        return class_labels
    

    def predict_proba(self, X) -> np.ndarray:
        X = _negative_dataframe_indices(X)
        if self.n_jobs > 1:
            parallel = Parallel(self.n_jobs)
            distributions = parallel(
                delayed(self._predict_proba_tree)(X, tree) for tree in self.trees
            )
        else:
            distributions = [self._predict_proba_tree(X, tree) for tree in self.trees]
        distributions = np.array(distributions)
        distributions = np.sum(distributions, axis=0)
        normalize(distributions, copy=False, norm="l1")
        return distributions

    def get_exemplars(self):
        unique_class_labels = np.unique(self.y)
        n_unique_class_labels = len(unique_class_labels)
        chosen_instances = [None] * n_unique_class_labels
        for class_label_index in range(n_unique_class_labels):
            class_label = unique_class_labels[class_label_index]
            indices = np.argwhere(self.y == class_label)
            indices = np.ravel(indices)
            index = self._random_object.choice(indices)
            instance = self.X.iloc[index, :]
            chosen_instances[class_label_index] = instance
        return chosen_instances, unique_class_labels

    def _distance_measure(self):
        return self.pick_distance_measure()

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        if parameter_set == "results_comparison":
            return {"n_estimators": 3, "max_depth": 2, "n_stump_evaluations": 2}
        else:
            param1 = {"n_estimators": 2, "max_depth": 1, "n_stump_evaluations": 1}
            param2 = {
                "n_estimators": 4,
                "max_depth": 2,
                "n_stump_evaluations": 3,
                "distance_measure": "dtw",
            }
            return [param1, param2]


def arg_bests(array, comparator):
    indices = [0]
    best = array[0]
    for index in range(1, len(array)):
        value = array[index]
        comparison_result = comparator(value, best)
        if comparison_result >= 0:
            if comparison_result > 0:
                indices = []
                best = value
            indices.append(index)
    return indices

def _pick_from_indices(array, indices):
    return [array[idx] for idx in indices]

def _bests(array, comparator):
    indices = arg_bests(array, comparator)
    return _pick_from_indices(array, indices)

def _mins(array, getter=None):
    indices = _arg_mins(array, getter)
    return _pick_from_indices(array, indices)

def maxs(array, getter=None):
    indices = _arg_maxs(array, getter)
    return _pick_from_indices(array, indices)

def min_random(array, rand, getter=None):
    """Return the minimum value in 'array' by the chosen comparator,
    breaking ties at random using 'rand'.
    """
    index = _arg_min(array, rand, getter)
    return array[index]

def _arg_max(array, rand, getter=None):
    return rand.choice(_arg_maxs(array, getter))

def _max(array, rand, getter=None):
    return array[_arg_max(array, rand, getter)]

def _best(array, comparator, rand):
    return rand.choice(_bests(array, comparator))

def _arg_best(array, comparator, rand):
    return rand.choice(arg_bests(array, comparator))

def _arg_min(array, rand, getter=None):
    return rand.choice(_arg_mins(array, getter))

def _arg_mins(array, getter=None):
    return arg_bests(array, _chain(_less_than, getter))

def _arg_maxs(array, getter=None):
    return arg_bests(array, _chain(_more_than, getter))

def _chain(func, getter=None):
    if getter is None:
        return func
    else:
        return lambda a, b: func(getter(a), getter(b))

def _more_than(a, b):
    if a < b:
        return -1
    elif a > b:
        return 1
    else:
        return 0

def _less_than(a, b):
    if a < b:
        return 1
    elif a > b:
        return -1
    else:
        return 0


def convert_3d_numpy_to_nested_df(X_3d):
    """
    Convert a 3D NumPy array of shape (n_instances, n_channels, series_length)
    into a nested pandas DataFrame of shape (n_instances, n_channels),
    where each cell is a 1D numpy array of length series_length.
    """
    n_instances, n_channels, series_length = X_3d.shape
    data = {}
    for ch in range(n_channels):
        # For each channel/dimension, collect the time series for all instances
        data[ch] = [X_3d[i, ch, :] for i in range(n_instances)]
    # Build a DataFrame with n_instances rows and n_channels columns
    df = pd.DataFrame(data)
    return df


def _negative_dataframe_indices(X):
    """
    Ensure X is a pandas DataFrame with strictly *negative* row indices.
    If X is a NumPy array, convert to a DataFrame. If it is 3D, convert to a nested DataFrame.
    Then ensure the resulting DataFrame has an index [-1, -2, -3, ..., -(n_instances)].
    """
    import pandas as pd
    import numpy as np

    # If X is not a DataFrame, convert it
    if not isinstance(X, pd.DataFrame):
        if isinstance(X, np.ndarray):
            # If it's 3D, convert to nested DataFrame
            if X.ndim == 3:
                X = convert_3d_numpy_to_nested_df(X)
            else:
                X = pd.DataFrame(X)
        else:
            X = pd.DataFrame(X)

    # Now X is definitely a DataFrame. Check if the index is >= 0 or not unique in the desired way.
    if np.any(X.index >= 0) or len(np.unique(X.index)) > 1:
        X = X.copy(deep=True)
        # Reindex from -1 downward to -len(X)
        X.index = np.arange(-1, -len(X.index) - 1, step=-1)
    return X

def _positive_dataframe_indices(X):
    """
    Ensure X is a pandas DataFrame with non-negative row indices.
    If X is a NumPy array, convert to a DataFrame. If it is 3D, convert to a nested DataFrame.
    Then ensure that the resulting DataFrame has an index from 0 .. (n-1).
    """
    import pandas as pd
    import numpy as np

    # If X is not a DataFrame, convert it
    if not isinstance(X, pd.DataFrame):
        if isinstance(X, np.ndarray):
            # If it's 3D, convert to nested DataFrame
            if X.ndim == 3:
                X = convert_3d_numpy_to_nested_df(X)
            else:
                # e.g., 2D array of shape (n_instances, something)
                X = pd.DataFrame(X)
        else:
            # If it's something else (list, etc.), turn it into a DataFrame
            X = pd.DataFrame(X)

    # Now X is definitely a DataFrame. Check if the index is negative or not strictly [0..n-1]
    # We can reindex if needed.
    if np.any(X.index < 0) or len(np.unique(X.index)) > 1:
        X = X.copy(deep=True)
        X.index = np.arange(0, len(X.index))
    return X

def _stdp(X):
    sum_ = 0
    sum_sq = 0
    num_instances = X.shape[0]
    num_dimensions = X.shape[1]
    num_values = 0
    for instance_index in range(num_instances):
        for dimension_index in range(num_dimensions):
            instance = X.iloc[instance_index, dimension_index]
            for value in instance:
                num_values += 1
                sum_ += value
                sum_sq += value**2
    mean = sum_ / num_values
    stdp_val = math.sqrt(sum_sq / num_values - mean**2)
    return stdp_val

def _bin_instances_by_class(X, class_labels):
    bins = {}
    for class_label in np.unique(class_labels):
        bins[class_label] = []
    num_instances = X.shape[0]
    for instance_index in range(num_instances):
        instance = X.iloc[instance_index, :]
        c = class_labels[instance_index]
        bins[c].append(instance)
    return bins

def _max_instance_dimension_length(X, dimension):
    num_instances = X.shape[0]
    max_len = -1
    for instance_index in range(num_instances):
        instance = X.iloc[instance_index, dimension]
        if len(instance) > max_len:
            max_len = len(instance)
    return max_len

def _max_instance_length(X):
    # For univariate, we just look at column 0
    # but if you have multiple dims, adapt as needed
    max_length = len(X.iloc[0, 0])
    return max_length
