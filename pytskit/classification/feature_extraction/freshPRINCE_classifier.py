# Adapted from sktime FreshPRINCE: 
# https://github.com/sktime/sktime/blob/main/sktime/classification/feature_based/_fresh_prince.py

import numpy as np
import time
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state
from sklearn import clone
from sklearn.pipeline import make_pipeline
import ast
from ..classifier import TimeSeriesClassifier
from ..dictionary.sfa.check import check_X_y

from pytskit.transform.feature_extraction.catch22_transform import Catch22
from pytskit.classification.shapelet.ShapeletTransformClassifier import _clone_estimator

def get_config_from_string(parts):
    """
    Helper function to extract the configuration of a certain function from the column name.
    The column name parts (split by "__") should be passed to this function. It will skip the
    kind name and the function name and only use the parameter parts. These parts will be split up on "_"
    into the parameter name and the parameter value. This value is transformed into a python object
    (for example is "(1, 2, 3)" transformed into a tuple consisting of the ints 1, 2 and 3).

    Returns None of no parameters are in the column name.

    :param parts: The column name split up on "__"
    :type parts: list
    :return: a dictionary with all parameters, which are encoded in the column name.
    :rtype: dict
    """
    relevant_parts = parts[2:]
    if not relevant_parts:
        return

    config_kwargs = [s.rsplit("_", 1)[0] for s in relevant_parts]
    config_values = [s.rsplit("_", 1)[1] for s in relevant_parts]

    dict_if_configs = {}

    for key, value in zip(config_kwargs, config_values):
        if value.lower() == "nan":
            dict_if_configs[key] = np.NaN
        elif value.lower() == "-inf":
            dict_if_configs[key] = np.NINF
        elif value.lower() == "inf":
            dict_if_configs[key] = np.PINF
        else:
            dict_if_configs[key] = ast.literal_eval(value)

    return dict_if_configs

def set_random_state(estimator, random_state=0):
    """Assign a random_state to an estimator and all of its children."""
    random_state = check_random_state(random_state)
    to_set = {}
    for key in sorted(estimator.get_params(deep=True)):
        if key == "random_state" or key.endswith("__random_state"):
            to_set[key] = random_state.randint(np.iinfo(np.int32).max)
    if to_set:
        estimator.set_params(**to_set)


def _clone_estimator(base_estimator, random_state=None):
    """Clone an estimator, optionally setting its random_state."""
    estimator = clone(base_estimator)
    if random_state is not None:
        set_random_state(estimator, random_state)
    return estimator


def convert_to_numpy3D(X):
    """Convert X to a 3D numpy array of shape (n_samples, n_features, n_timepoints)."""
    # Case 1: X is already an ndarray
    if isinstance(X, np.ndarray):
        if X.ndim == 3:
            # Already (n_samples, n_features, n_timepoints)
            return X
        elif X.ndim == 2:
            # Interpret as (n_samples, n_timepoints) -> add a features axis
            # shape becomes (n_samples, 1, n_timepoints)
            return X[:, np.newaxis, :]
        else:
            raise ValueError(
                f"Expected 2D or 3D numpy array, but got shape={X.shape}"
            )

    # Case 2: X is a list of arrays
    elif isinstance(X, list):
        # Each entry is a 1D or 2D array. We'll stack them into (n_samples, n_features, n_timepoints).
        array_list = []
        for x in X:
            x = np.asarray(x)
            if x.ndim == 1:
                # Make it (1, timepoints)
                x = x[np.newaxis, :]
            elif x.ndim > 2:
                raise ValueError(
                    f"List elements must be at most 2D; got shape={x.shape}"
                )
            array_list.append(x)
        return np.stack(array_list, axis=0)

    else:
        raise ValueError(
            f"Cannot convert type {type(X)} to a 3D numpy array. "
            "Please provide a numpy array or a list of numpy arrays."
        )


class RotationForest(BaseEstimator):
    """A rotation forest (RotF) vector classifier.

    Implementation of the Rotation Forest classifier described in Rodriguez et al
    (2013) [1]. Builds a forest of trees on random portions of the data
    transformed using PCA.

    Parameters
    ----------
    n_estimators : int, default=200
        Number of estimators to build for the ensemble.
    min_group : int, default=3
        The minimum size of an attribute subsample group.
    max_group : int, default=3
        The maximum size of an attribute subsample group.
    remove_proportion : float, default=0.5
        The proportion of cases to be removed per group.
    base_estimator : BaseEstimator or None, default=None
        Base estimator for the ensemble. By default, uses
        DecisionTreeClassifier(criterion="entropy").
    time_limit_in_minutes : int, default=0
        Time contract to limit build time in minutes, overriding `n_estimators`.
        Default of `0` means `n_estimators` is used.
    contract_max_n_estimators : int, default=500
        Max number of estimators to build when `time_limit_in_minutes` is set.
    save_transformed_data : bool, default=False
        Save the data transformed in fit for use in `_get_train_probs`.
    n_jobs : int, default=1
        Number of parallel jobs for fit/predict. -1 uses all processors.
    random_state : int, RandomState instance or None, default=None
        For reproducibility.

    Attributes
    ----------
    classes_ : ndarray
        The unique class labels in the training set.
    n_classes_ : int
        Number of unique classes.
    n_instances_ : int
        Number of training samples.
    n_atts_ : int
        Number of (useful) features.
    transformed_data_ : list of length n_estimators
        The PCA-transformed training data for each estimator.
    estimators_ : list of length n_estimators
        The fitted estimators.
    """

    def __init__(
        self,
        n_estimators=200,
        min_group=3,
        max_group=3,
        remove_proportion=0.5,
        base_estimator=None,
        time_limit_in_minutes=0.0,
        contract_max_n_estimators=500,
        save_transformed_data=False,
        n_jobs=1,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.min_group = min_group
        self.max_group = max_group
        self.remove_proportion = remove_proportion
        self.base_estimator = base_estimator
        self.time_limit_in_minutes = time_limit_in_minutes
        self.contract_max_n_estimators = contract_max_n_estimators
        self.save_transformed_data = save_transformed_data
        self.n_jobs = n_jobs
        self.random_state = random_state

        super().__init__()

    def fit(self, X, y):
        from joblib import Parallel, delayed

        if isinstance(X, np.ndarray) and len(X.shape) == 3 and X.shape[1] == 1:
            X = np.reshape(X, (X.shape[0], -1))
        elif isinstance(X, pd.DataFrame) and len(X.shape) == 2:
            X = X.to_numpy()
        elif not isinstance(X, np.ndarray) or len(X.shape) > 2:
            raise ValueError(
                "RotationForest expects 2D array-like input. "
                "Got shape={}".format(X.shape)
            )

        X, y = self._validate_data(X=X, y=y, ensure_min_samples=2)
        self.n_instances_, self.n_atts_ = X.shape
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self._class_dictionary = {c: idx for idx, c in enumerate(self.classes_)}

        # If only one class, no need to build anything
        if self.n_classes_ == 1:
            self._is_fitted = True
            return self

        # Default base estimator if none provided
        if self.base_estimator is None:
            self._base_estimator = DecisionTreeClassifier(criterion="entropy")
        else:
            self._base_estimator = self.base_estimator

        # Remove useless attributes (constant columns)
        self._useful_atts = ~np.all(X[1:] == X[:-1], axis=0)
        X = X[:, self._useful_atts]
        self._n_atts = X.shape[1]

        # Normalize attributes
        self._min = X.min(axis=0)
        self._ptp = X.max(axis=0) - self._min
        X = (X - self._min) / self._ptp

        # Per-class subsets
        X_cls_split = [X[y == c] for c in self.classes_]

        # Possibly use time-limit
        time_limit = self.time_limit_in_minutes * 60
        start_time = time.time()
        train_time = 0

        self.estimators_ = []
        self._pcas = []
        self._groups = []
        self.transformed_data_ = []

        if time_limit > 0:
            self._n_estimators = 0
            while (
                train_time < time_limit
                and self._n_estimators < self.contract_max_n_estimators
            ):
                # Build multiple estimators in parallel
                fits = Parallel(n_jobs=self.n_jobs)(
                    delayed(self._fit_estimator)(X, X_cls_split, y, i)
                    for i in range(self.n_jobs)
                )
                (ests, pcas, groups, X_transformed) = zip(*fits)
                self.estimators_ += ests
                self._pcas += pcas
                self._groups += groups
                self.transformed_data_ += X_transformed
                self._n_estimators += self.n_jobs
                train_time = time.time() - start_time
        else:
            self._n_estimators = self.n_estimators
            fits = Parallel(n_jobs=self.n_jobs)(
                delayed(self._fit_estimator)(X, X_cls_split, y, i)
                for i in range(self._n_estimators)
            )
            self.estimators_, self._pcas, self._groups, self.transformed_data_ = zip(
                *fits
            )

        self._is_fitted = True
        return self

    def _fit_estimator(self, X, X_cls_split, y, idx):
        rs = self.random_state
        if rs is not None:
            # a different random seed for each parallel job
            rs = (rs * 37 * (idx + 1)) % np.iinfo(np.int32).max
        rng = check_random_state(rs)

        groups = self._generate_groups(rng)
        pcas = []

        # Perform PCA in each group, using random subset of classes
        for group in groups:
            chosen_classes = rng.choice(
                range(self.n_classes_),
                size=rng.randint(1, self.n_classes_ + 1),
                replace=False,
            )
            X_t = np.zeros((0, len(group)))
            for cls_idx in chosen_classes:
                X_t = np.concatenate((X_t, X_cls_split[cls_idx][:, group]), axis=0)

            # remove a random subset
            num_remove = max(1, int(X_t.shape[0] * self.remove_proportion))
            sample_idx = rng.choice(X_t.shape[0], num_remove, replace=False)
            X_t = X_t[sample_idx]

            # Fit PCA (handle any numeric instability)
            while True:
                pca = PCA(random_state=rs)
                with np.errstate(divide="ignore", invalid="ignore"):
                    pca.fit(X_t)
                if not np.isnan(pca.explained_variance_ratio_).all():
                    break
                # add random data if needed
                X_t = np.concatenate(
                    (X_t, rng.random_sample((10, X_t.shape[1]))), axis=0
                )
            pcas.append(pca)

        # Transform full X
        X_trans_arrays = []
        for i, group in enumerate(groups):
            arr = pcas[i].transform(X[:, group])
            X_trans_arrays.append(arr)

        X_t = np.concatenate(X_trans_arrays, axis=1)
        X_t = np.nan_to_num(X_t, nan=0.0, posinf=0.0, neginf=0.0)

        # Fit base estimator
        tree = _clone_estimator(self._base_estimator, rs)
        tree.fit(X_t, y)
        saved_data = X_t if self.save_transformed_data else None

        return tree, pcas, groups, saved_data

    def _generate_groups(self, rng):
        """Randomly partition attributes into groups of size in [min_group, max_group]."""
        permutation = rng.permutation(np.arange(self._n_atts))
        group_size_count = np.zeros(self.max_group - self.min_group + 1)
        n_attributes = 0
        n_groups = 0
        while n_attributes < self._n_atts:
            offset = rng.randint(group_size_count.shape[0])  # e.g. 0..(max-min)
            group_size_count[offset] += 1
            n_attributes += self.min_group + offset
            n_groups += 1

        groups = []
        current_attribute = 0
        current_size = 0
        for _ in range(n_groups):
            # find a group size that hasn't been exhausted
            while group_size_count[current_size] == 0:
                current_size += 1
            group_size_count[current_size] -= 1

            size = self.min_group + current_size
            group = np.zeros(size, dtype=int)
            for k in range(size):
                if current_attribute < permutation.shape[0]:
                    group[k] = permutation[current_attribute]
                else:
                    # fallback if there's a mismatch
                    group[k] = permutation[rng.randint(permutation.shape[0])]
                current_attribute += 1
            groups.append(group)

        return groups

    def predict(self, X):
        """Predict class labels using majority probability from all estimators."""
        if not self._is_fitted:
            raise ValueError("RotationForest has not been fitted yet.")

        rng = check_random_state(self.random_state)
        probas = self.predict_proba(X)
        predictions = []
        for row in probas:
            best_indices = np.flatnonzero(row == row.max())
            chosen = rng.choice(best_indices)
            predictions.append(self.classes_[chosen])
        return np.array(predictions)

    def predict_proba(self, X):
        """Predict class probabilities by averaging probabilities from all estimators."""
        from joblib import Parallel, delayed

        if not self._is_fitted:
            raise ValueError("RotationForest has not been fitted yet.")

        if isinstance(X, np.ndarray) and len(X.shape) == 3 and X.shape[1] == 1:
            X = np.reshape(X, (X.shape[0], -1))
        elif isinstance(X, pd.DataFrame) and len(X.shape) == 2:
            X = X.to_numpy()
        elif not isinstance(X, np.ndarray) or len(X.shape) > 2:
            raise ValueError(
                "RotationForest expects 2D array-like input for predict. "
                f"Got shape={X.shape}"
            )

        X = self._validate_data(X, reset=False)
        # remove useless attributes
        X = X[:, self._useful_atts]
        # normalize
        X = (X - self._min) / self._ptp

        # Get probabilities from each estimator
        y_probas = Parallel(n_jobs=self.n_jobs)(
            delayed(self._predict_proba_for_estimator)(
                X,
                self.estimators_[i],
                self._pcas[i],
                self._groups[i],
            )
            for i in range(self._n_estimators)
        )
        # Average
        output = np.sum(y_probas, axis=0) / self._n_estimators
        return output

    def _predict_proba_for_estimator(self, X, clf, pcas, groups):
        # transform
        X_trans_arrays = []
        for i, group in enumerate(groups):
            arr = pcas[i].transform(X[:, group])
            X_trans_arrays.append(arr)
        X_t = np.concatenate(X_trans_arrays, axis=1)
        X_t = np.nan_to_num(X_t, nan=0.0, posinf=0.0, neginf=0.0)

        # predict
        probas = clf.predict_proba(X_t)
        # align columns
        if probas.shape[1] != self.n_classes_:
            new_probas = np.zeros((probas.shape[0], self.n_classes_))
            for i, cls in enumerate(clf.classes_):
                cls_idx = self._class_dictionary[cls]
                new_probas[:, cls_idx] = probas[:, i]
            probas = new_probas
        return probas

    def _get_train_probs(self, X, y):
        """Get out-of-bag estimates for the training data. Only works if save_transformed_data=True."""
        from joblib import Parallel, delayed

        if not self.save_transformed_data:
            raise ValueError("Currently only works with saved transform data.")
        if self.n_classes_ == 1:
            # trivial case
            return np.repeat([[1.0]], len(X), axis=0)

        X = self._validate_data(X=X, reset=False)
        n_instances, n_atts = X.shape
        if n_instances != self.n_instances_ or n_atts != self.n_atts_:
            raise ValueError(
                "Mismatch in shape of X for generating train probabilities."
            )

        p = Parallel(n_jobs=self.n_jobs)(
            delayed(self._train_probas_for_estimator)(y, i)
            for i in range(self._n_estimators)
        )
        y_probas, oobs = zip(*p)

        results = np.sum(y_probas, axis=0)
        divisors = np.zeros(n_instances)
        for oob in oobs:
            for inst in oob:
                divisors[inst] += 1

        for i in range(n_instances):
            if divisors[i] == 0:
                # If no out-of-bag coverage, uniform
                results[i] = np.ones(self.n_classes_) * (1.0 / self.n_classes_)
            else:
                results[i] = results[i] / divisors[i]

        return results

    def _train_probas_for_estimator(self, y, idx):
        """Helper for out-of-bag train probability estimation."""
        rs = self.random_state
        if rs is not None:
            rs = (rs * 37 * (idx + 1)) % np.iinfo(np.int32).max
        rng = check_random_state(rs)

        indices = np.arange(self.n_instances_)
        subsample = rng.choice(self.n_instances_, size=self.n_instances_)
        oob = [n for n in indices if n not in subsample]

        results = np.zeros((self.n_instances_, self.n_classes_))
        if len(oob) == 0:
            return (results, oob)

        clf = _clone_estimator(self._base_estimator, rs)
        clf.fit(self.transformed_data_[idx][subsample], y[subsample])
        probas = clf.predict_proba(self.transformed_data_[idx][oob])

        if probas.shape[1] != self.n_classes_:
            newp = np.zeros((probas.shape[0], self.n_classes_))
            for i, cls in enumerate(clf.classes_):
                cls_idx = self._class_dictionary[cls]
                newp[:, cls_idx] = probas[:, i]
            probas = newp

        for n_ind, inst in enumerate(oob):
            results[inst] += probas[n_ind]

        return (results, oob)


class FreshPRINCE(TimeSeriesClassifier):
    """Fresh Pipeline with RotatIoN forest Classifier.

    This classifier transforms the input data using TSFresh [1]_
    to extract features and then builds a RotationForest estimator on the features.

    Parameters
    ----------
    default_fc_parameters : str, default="comprehensive"
        Set of TSFresh features to extract: "minimal", "efficient", or "comprehensive".
    n_estimators : int, default=200
        Number of estimators for the RotationForest ensemble.
    save_transformed_data : bool, default=False
        Whether to store the transformed data for out-of-bag access.
    verbose : int, default=0
        Level of verbosity. 0 is silent, higher means more logs.
    n_jobs : int, default=1
        Number of parallel workers in both TSFresh and RotationForest.
    chunksize : int or None, default=None
        TSFresh chunk size for parallel extraction.
    random_state : int or None, default=None
        Seed for randomization.

    See Also
    --------
    TSFreshFeatureExtractor, RotationForest

    References
    ----------
    .. [1] Christ, M., Braun, N., Neuffer, J. and Kempa-Liehr A.W. (2018).
        Time Series FeatuRe Extraction on basis of Scalable Hypothesis tests
        (tsfresh -- A Python package). Neurocomputing 307 (2018) 72-77
    """

    _tags = {
        "authors": ["MatthewMiddlehurst"],
        "python_version": "<3.10",
        "python_dependencies": "tsfresh",
        "capability:multivariate": True,
        "capability:multithreading": True,
        "capability:train_estimate": True,
        "capability:predict_proba": True,
        "classifier_type": "feature",
    }

    def __init__(
        self,
        default_fc_parameters="comprehensive",
        n_estimators=200,
        save_transformed_data=False,
        verbose=0,
        n_jobs=1,
        chunksize=None,
        random_state=None,
        outlier_norm=False,
        replace_nans=True,
    ):
        self.default_fc_parameters = default_fc_parameters
        self.n_estimators = n_estimators
        self.save_transformed_data = save_transformed_data
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.chunksize = chunksize
        self.random_state = random_state
        self.n_instances_ = 0
        self.n_dims_ = 0
        self.series_length_ = 0
        self.transformed_data_ = None
        self._rotf = None
        self._tsfresh = None
        self.outlier_norm = outlier_norm
        self.replace_nans = replace_nans

        transformer = Catch22(
            outlier_norm=self.outlier_norm, replace_nans=self.replace_nans
        )
        estimator = RotationForest(n_estimators=self.n_estimators)
        estimator = _clone_estimator(estimator, random_state)
        self.estimator_ = make_pipeline(transformer, estimator)

    def fit(self, X, y):
        """Fit FreshPRINCE (Catch22 + RotationForest) on training data.

        Parameters
        ----------
        X : array-like
            3D time-series data, shape (n_instances, n_dims, series_length),
            or anything `convert_to_numpy3D` can handle.
        y : array-like, shape (n_instances,)
            Class labels.

        Returns
        -------
        self
        """
        # coerce to proper 3D numpy
        X, y = check_X_y(X, y, coerce_to_numpy=True)
        X = convert_to_numpy3D(X)

        # store basic shape + class info
        self.n_instances_, self.n_dims_, self.series_length_ = X.shape
        self.classes_, _ = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)

        # fit the internal sklearn pipeline: Catch22 -> RotationForest
        self.estimator_.fit(X, y)

        self._is_fitted = True
        return self

    def predict(self, X):
        """Predict class labels for given time series.

        Parameters
        ----------
        X : array-like
            3D time-series data, shape (n_instances, n_dims, series_length),
            or anything `convert_to_numpy3D` can handle.

        Returns
        -------
        y_pred : np.ndarray, shape (n_instances,)
            Predicted class labels.
        """
        if not getattr(self, "_is_fitted", False):
            raise ValueError("FreshPRINCE is not fitted yet.")

        X = convert_to_numpy3D(X)
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        """Predict class probabilities for given time series.

        Parameters
        ----------
        X : array-like
            3D time-series data.

        Returns
        -------
        proba : np.ndarray, shape (n_instances, n_classes)
        """
        if not getattr(self, "_is_fitted", False):
            raise ValueError("FreshPRINCE is not fitted yet.")

        X = convert_to_numpy3D(X)
        return self.estimator_.predict_proba(X)
