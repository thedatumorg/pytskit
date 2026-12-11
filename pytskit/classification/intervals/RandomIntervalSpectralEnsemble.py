import numpy as np
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_random_state

from pytskit.classification.classifier import TimeSeriesClassifier
from pytskit.transform.spectral import ACF, PowerSpectrum, _round_to_nearest_power_of_two

# Adapted from sktime RandomIntervalSpectralEnsemble
# https://www.sktime.net/en/stable/

__author__ = ["MarkKikta"]


def _make_estimator(base_estimator, random_state=None):
    """Fit a tree on cases (X,y), where y is the target variable.

            Build an information gain based tree for continuous attributes using the
            margin gain metric for ties.

            Parameters
            ----------
            X : 2d ndarray or DataFrame of shape = [n_instances, n_attributes]
                The training data.
            y : array-like, shape = [n_instances]
                The class labels.

            Returns
            -------
            self :
                Reference to self.

            Notes
            -----
            Changes state by creating a fitted model that updates attributes
            ending in "_".
            """
    estimator = clone(base_estimator)
    estimator.set_params(**{"random_state": random_state})
    return estimator

def _parallel_build_trees(X, y, tree, interval, lag, acf_min_values):
    """Fit a tree on cases (X,y), where y is the target variable.

            Build an information gain based tree for continuous attributes using the
            margin gain metric for ties.

            Parameters
            ----------
            X : 2d ndarray or DataFrame of shape = [n_instances, n_attributes]
                The training data.
            y : array-like, shape = [n_instances]
                The class labels.

            Returns
            -------
            self :
                Reference to self.

            Notes
            -----
            Changes state by creating a fitted model that updates attributes
            ending in "_".
            """
    temp_lag = lag
    if temp_lag > interval[1] - interval[0] - acf_min_values:
        temp_lag = interval[1] - interval[0] - acf_min_values
    if temp_lag < 0:
        temp_lag = 1
    temp_lag = int(temp_lag)
    transformed_x = _transform(X, interval, temp_lag)
    tree.fit(transformed_x, y)

    return temp_lag, tree

def _predict_proba_for_estimator(X, estimator, interval, lag):
    """Private function used to predict class probabilities in parallel."""
    transformed_x = _transform(X, interval, lag)
    return estimator.predict_proba(transformed_x)

def _select_interval(min_interval, max_interval, series_length, rng, method=3):
    """Private function used to select an interval for a single tree."""
    interval = np.empty(2, dtype=int)
    if method == 0:
        interval[0] = rng.randint(series_length - min_interval)
        interval[1] = rng.randint(interval[0] + min_interval, series_length)
    else:
        if rng.randint(2):
            interval[0] = rng.randint(series_length - min_interval)
            interval_range = min(series_length - interval[0], max_interval)
            length = rng.randint(min_interval, interval_range)
            interval[1] = interval[0] + length
        else:
            interval[1] = rng.randint(min_interval, series_length)
            interval_range = min(interval[1], max_interval)
            length = (
                3
                if interval_range == min_interval
                else rng.randint(min_interval, interval_range)
            )
            interval[0] = interval[1] - length
    return interval

def _transform(X, interval, lag):
    """Compute the ACF and PS for given intervals of input data X."""

    n_instances, _ = X.shape
    acf_x = np.empty(shape=(n_instances, lag))
    ps_len = _round_to_nearest_power_of_two(interval[1] - interval[0])
    ps_x = np.empty(shape=(n_instances, ps_len))
    
    acf = ACF(lag)
    ps = PowerSpectrum(n=ps_len * 2)
    
    for j in range(n_instances):
        interval_x = X[j, interval[0] : interval[1]]
        acf_x[j] = acf.transform(interval_x)
        ps_x[j] = ps.transform(interval_x)
    transformed_x = np.concatenate((ps_x, acf_x), axis=1)

    return transformed_x

class RandomIntervalSpectralEnsemble(TimeSeriesClassifier):
    """Random Interval Spectral Ensemble (RISE).

   Input: n series length m
   For each tree
       - sample a random intervals
       - take the ACF and PS over this interval, and concatenate features
       - build tree on new features
   Ensemble the trees through averaging probabilities.

   Parameters
   ----------
   n_estimators : int, default=200
       The number of trees in the forest.
   min_interval : int, default=16
       The minimum width of an interval.
   acf_lag : int, default=100
       The maximum number of autocorrelation terms to use.
   acf_min_values : int, default=4
       Never use fewer than this number of terms to find a correlation.
   random_state : int, RandomState instance or None, default=None
       If int, random_state is the seed used by the random number generator;
       If RandomState instance, random_state is the random number generator;
       If None, the random number generator is the RandomState instance used
       by `np.random`.

   References
   ----------
   .. [1] Jason Lines, Sarah Taylor and Anthony Bagnall, "Time Series Classification
      with HIVE-COTE: The Hierarchical Vote Collective of Transformation-Based
      Ensembles", ACM Transactions on Knowledge and Data Engineering, 12(5): 2018
   """

    def __init__(self,
        n_estimators=500,
        max_interval=0,
        min_interval=16,
        acf_lag=100,
        acf_min_values=4,
        random_state=None
    ):
        self.n_estimators = n_estimators
        self.max_interval = max_interval
        self.min_interval = min_interval
        self.acf_lag = acf_lag
        self.acf_min_values = acf_min_values
        self.random_state = random_state

        self.intervals_ = []

        self.base_estimator = DecisionTreeClassifier(random_state=random_state)
        
        self.name = "RandomIntervalSpectralEnsemble"
        
    def fit(self,X,y):
        """Build a forest of trees from the training set (X, y).
        using random intervals and spectral features.

        Parameters
        ----------
        X : array-like or sparse matrix of shape = [n_instances,
        n_timepoints]
            The training input samples. 
            RISE has no bespoke method for multivariate classification as yet.
        y : array-like, shape = [n_instances]
            The class labels.

        Returns
        -------
        self : object
        """
        
        X = X.squeeze(1)
        n_instances, self.series_length = X.shape
        self.min_interval_, self.max_interval_ = self.min_interval, self.max_interval
        if self.max_interval_ not in range(1, self.series_length):
            self.max_interval_ = self.series_length
        if self.min_interval_ not in range(1, self.series_length + 1):
            self.min_interval_ = self.series_length // 2

        rng = check_random_state(self.random_state)

        self.estimators_ = []
        self.intervals_ = np.empty((self.n_estimators, 2), dtype=int)
        self.intervals_[:] = [
        
            _select_interval(
                self.min_interval_, self.max_interval_, self.series_length, rng
            )
        
            for _ in range(self.n_estimators)
        ]

        # Check lag against global properties
        self.acf_lag_ = self.acf_lag
        if self.acf_lag > self.series_length - self.acf_min_values:
            self.acf_lag_ = self.series_length - self.acf_min_values
        if self.acf_lag < 0:
            self.acf_lag_ = 1
        self.lags = np.zeros(self.n_estimators, dtype=int)

        trees = [
            _make_estimator(
                self.base_estimator, random_state=rng.randint(np.iinfo(np.int32).max)
            )
            for _ in range(self.n_estimators)
        ]
       
        worker_rets = []
        for i, tree in enumerate(trees):
            worker_rets.append(
                _parallel_build_trees(
                    X,
                    y,
                    tree,
                    self.intervals_[i],
                    self.acf_lag_,
                    self.acf_min_values,
                )
            )

        # Collect lags and newly grown trees
        for i, (lag, tree) in enumerate(worker_rets):
            self.lags[i] = lag
            self.estimators_.append(tree)

        return self
    
    def predict(self,X):
        """Find predictions for all cases in X.

        Built on top of `predict_proba`.

        Parameters
        ----------
        X : array-like or sparse matrix of shape = [n_instances, n_timepoints]
            The input samples.  RISE has no
            bespoke method for multivariate classification as yet.

        Returns
        -------
        y : array of shape = [n_instances]
            The predicted classes.
        """
        
        proba = self.predict_proba(X)
        return np.asarray([np.argmax(prob) for prob in proba])
    
    def predict_proba(self,X):
        """Find probability estimates for each class for all cases in X.

        Parameters
        ----------
        X : array-like or sparse matrix of shape = [n_instances, n_timepoints]
            The input samples. RISE has no
            bespoke method for multivariate classification as yet.

        Returns
        -------
        output : array of shape = [n_instances, n_classes]
            The class probabilities of all cases.
        """
        
        X = X.squeeze(1)

        n_instances, n_columns = X.shape
        if n_columns != self.series_length:
            raise ValueError(
                "ERROR number of attributes in the train does not match "
                "that in the test data."
            )

        # Parallel loop
        all_proba = []
        for i in range(self.n_estimators):
            all_proba.append(
                _predict_proba_for_estimator(
                    X,
                    self.estimators_[i],
                    self.intervals_[i],
                    self.lags[i]
                )
            )

        return np.sum(all_proba, axis=0) / self.n_estimators
    
    def save(path= None,name=None,X=None):
        pass
    
