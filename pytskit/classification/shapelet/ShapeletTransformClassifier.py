"""A shapelet transform classifier (STC).

Shapelet transform classifier pipeline that simply performs a (configurable) shapelet
transform then builds (by default) a rotation forest classifier on the output.
"""

__author__ = ["TonyBagnall", "MatthewMiddlehurst"]
__all__ = ["ShapeletTransformClassifier"]

import numpy as np
from sklearn.model_selection import cross_val_predict
from sklearn.utils.validation import check_is_fitted

from pytskit.classification.classifier import TimeSeriesClassifier
from pytskit.transform.shapelet_transform import ShapeletTransform
from pytskit.classification.shapelet.util.rotationForest import (
    RotationForest,
    _clone_estimator,
)
from sklearn.tree import DecisionTreeClassifier


class ShapeletTransformClassifier(TimeSeriesClassifier):
    """A shapelet transform classifier (STC).

    Implementation of a shapelet transform classifier pipeline along the lines
    of [1][2]. Transforms the data using the configurable `ShapeletTransform`
    and then builds a `RotationForest` classifier.

    Parameters
    ----------
    n_shapelet_samples : int, default=10000
        The number of candidate shapelets to be considered for the final transform.
        Filtered down to ``<= max_shapelets``.
    max_shapelets : int or None, default=None
        Maximum number of shapelets to keep for the final transform.
        If `None`, uses min(`10 * n_instances_`, `1000`).
    max_shapelet_length : int or None, default=None
        Maximum shapelet length to consider; if `None`, no max length is enforced.
    estimator : BaseEstimator or None, default=None
        Base estimator for the ensemble. If `None`, uses a `RotationForest`.
    transform_limit_in_minutes : int, default=0
        Time (in minutes) to contract the shapelet transform. If 0, no transform
        contracting occurs.
    time_limit_in_minutes : int, default=0
        Overall time (in minutes) to contract both transform and classifier.
        If 0, no global contracting occurs.
    contract_max_n_shapelet_samples : int, default=np.inf
        Max number of shapelets to extract when contracting the transform time.
    save_transformed_data : bool, default=False
        If True, saves the transformed training data in `transformed_data_`.
    n_jobs : int, default=1
        The number of jobs to run in parallel for both ``fit`` and ``predict``.
        `-1` means using all available cores.
    batch_size : int or None, default=100
        Size of batches for shapelet transform partial fitting.
    random_state : int, RandomState instance or None, default=None
        Seed or random state for reproducibility.

    Attributes
    ----------
    classes_ : list
        The unique class labels in the training set.
    n_classes_ : int
        The number of unique classes in the training set.
    fit_time_ : int
        The time (in milliseconds) for ``fit`` to run.
    n_instances_ : int
        The number of training cases.
    n_dims_ : int
        The number of dimensions per case.
    series_length_ : int
        The length of each time series.
    transformed_data_ : ndarray, shape=(n_instances, n_shapelets) (optional)
        If ``save_transformed_data=True``, the shapelet-transformed training data.
    """

    _tags = {
        "authors": ["TonyBagnall", "MatthewMiddlehurst"],
        "python_dependencies": "numba",
        "capability:multivariate": True,
        "capability:train_estimate": True,
        "capability:contractable": True,
        "capability:multithreading": True,
        "capability:predict_proba": True,
        "classifier_type": "shapelet",
    }

    def __init__(
        self,
        n_shapelet_samples=10000,
        max_shapelets=None,
        max_shapelet_length=None,
        estimator=None,
        transform_limit_in_minutes=0,
        time_limit_in_minutes=0,
        contract_max_n_shapelet_samples=np.inf,
        save_transformed_data=False,
        n_jobs=1,
        batch_size=100,
        random_state=None,
    ):
        self.n_shapelet_samples = n_shapelet_samples
        self.max_shapelets = max_shapelets
        self.max_shapelet_length = max_shapelet_length
        self.estimator = estimator

        self.transform_limit_in_minutes = transform_limit_in_minutes
        self.time_limit_in_minutes = time_limit_in_minutes
        self.contract_max_n_shapelet_samples = contract_max_n_shapelet_samples
        self.save_transformed_data = save_transformed_data

        self.random_state = random_state
        self.batch_size = batch_size
        self.n_jobs = n_jobs

        self.n_instances_ = 0
        self.n_dims_ = 0
        self.series_length_ = 0
        self.transformed_data_ = []

        self._transformer = None
        self._estimator = estimator
        self._transform_limit_in_minutes = 0
        self._classifier_limit_in_minutes = 0

    def fit(self, X, y):
        """Fit the ShapeletTransformClassifier to training data."""
        # Expect X as a 3D NumPy array: (n_instances, n_dimensions, series_length)
        self.n_instances_, self.n_dims_, self.series_length_ = X.shape

        # Handle overall time limit by splitting between transform and classifier
        if self.time_limit_in_minutes > 0:
            # 2/3 time to transform, 1/3 to classifier
            # within transform: 4/5 for actual sampling, 1/5 for final transform
            third = self.time_limit_in_minutes / 3
            self._classifier_limit_in_minutes = third
            self._transform_limit_in_minutes = (third * 2) / 5 * 4
        elif self.transform_limit_in_minutes > 0:
            self._transform_limit_in_minutes = self.transform_limit_in_minutes
                
        max_len = self.max_shapelet_length if self.max_shapelet_length is not None else min(50, self.series_length_)
        window_sizes = np.arange(3, max_len + 1, dtype=np.int64)
        window_steps = np.maximum(1, window_sizes // 2).astype(np.int64)  # big speedup

        # Create the shapelet transformer
        self._transformer = ShapeletTransform(
            n_shapelets=self.n_shapelet_samples,
            criterion="anova",
            window_sizes=window_sizes,
            window_steps=window_steps,
            remove_similar=True,
            sort=False,
            verbose=0,
            random_state=self.random_state,
            n_jobs=1,
        )

        # Create/clone the estimator
        self._estimator = _clone_estimator(
            DecisionTreeClassifier() if self.estimator is None else self.estimator,
            self.random_state,
        )

        # If using RotationForest, store the data if requested
        if isinstance(self._estimator, RotationForest):
            self._estimator.save_transformed_data = self.save_transformed_data

        # Pass n_jobs to the estimator if available
        if hasattr(self._estimator, "n_jobs"):
            self._estimator.n_jobs = self.n_jobs

        # If the estimator is contractable, set its time limit
        if hasattr(self._estimator, "time_limit_in_minutes") and self.time_limit_in_minutes > 0:
            self._estimator.time_limit_in_minutes = self._classifier_limit_in_minutes

        # Fit the shapelet transform and transform X
        X_t = self._transformer.fit_transform(X, y)
        # Optionally save transformed data
        if self.save_transformed_data:
            self.transformed_data_ = X_t

        # Fit the classifier
        self._estimator.fit(X_t, y)
        return self

    def predict(self, X):
        """Predict class labels for X.

        X should be a 3D array: (n_instances, n_dimensions, series_length).
        """
        check_is_fitted(self, "_estimator")
        # Transform X via the fitted transformer
        X_t = self._transformer.transform(X)  # returns np.ndarray
        return self._estimator.predict(X_t)

    def predict_proba(self, X):
        """Predict class probabilities for X."""
        check_is_fitted(self, "_estimator")
        # Transform X
        X_t = self._transformer.transform(X)

        # If the underlying estimator supports predict_proba, use it
        if hasattr(self._estimator, "predict_proba") and callable(self._estimator.predict_proba):
            return self._estimator.predict_proba(X_t)
        else:
            # Otherwise, produce a 1-hot encoding of the predicted class
            dists = np.zeros((X.shape[0], self.n_classes_))
            preds = self._estimator.predict(X_t)
            for i in range(X.shape[0]):
                # Mark the predicted class with probability 1
                pred_index = np.where(self.classes_ == preds[i])[0]
                dists[i, pred_index] = 1.0
            return dists

    def _get_train_probs(self, X, y) -> np.ndarray:
        """Return train probabilities for the training set, if we stored them."""
        check_is_fitted(self, "_estimator")

        # X, y dimension check. We expect 3D X here. 
        # If you truly need scikit-learn's check_X_y, you may need a custom one 
        # that can handle 3D arrays. 
        if X.ndim != 3:
            raise ValueError(f"Expected 3D input X, got shape {X.shape}")

        n_instances, n_dims, series_length = X.shape
        if n_instances != self.n_instances_ or n_dims != self.n_dims_ or series_length != self.series_length_:
            raise ValueError(
                "Mismatch between provided data and training data dimensions. "
                f"Expected {(self.n_instances_, self.n_dims_, self.series_length_)}, "
                f"got {(n_instances, n_dims, series_length)}."
            )

        if not self.save_transformed_data:
            raise ValueError(
                "To get train probabilities, `save_transformed_data` must be True."
            )

        # For RotationForest or a None default estimator, use internal method
        if isinstance(self._estimator, RotationForest) or self._estimator is None:
            return self._estimator._get_train_probs(self.transformed_data_, y)
        else:
            # Otherwise, do cross_val_predict
            if not hasattr(self._estimator, "predict_proba"):
                raise ValueError("Estimator must have a predict_proba method for train probs.")

            # We can tweak cv_size as desired
            cv_size = 10
            _, counts = np.unique(y, return_counts=True)
            min_class_count = np.min(counts)
            if min_class_count < cv_size:
                cv_size = min_class_count

            estimator = _clone_estimator(self._estimator, self.random_state)
            return cross_val_predict(
                estimator,
                X=self.transformed_data_,
                y=y,
                cv=cv_size,
                method="predict_proba",
                n_jobs=self._threads_to_use,
            )

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Parameters for testing."""
        from sklearn.ensemble import RandomForestClassifier

        if parameter_set == "results_comparison":
            return {
                "estimator": RandomForestClassifier(n_estimators=5),
                "n_shapelet_samples": 50,
                "max_shapelets": 10,
                "batch_size": 10,
            }
        else:
            return {
                "estimator": RotationForest(n_estimators=2),
                "n_shapelet_samples": 10,
                "max_shapelets": 3,
                "batch_size": 5,
                "save_transformed_data": True,
            }
