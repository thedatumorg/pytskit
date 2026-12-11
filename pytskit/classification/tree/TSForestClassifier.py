# This TSForestClassifier is modified based on Sktime tsf, link to original file is
# https://github.com/sktime/sktime/blob/main/sktime/classification/interval_based/_tsf.py#L18
__author__ = ["wocqcm2"]

from pytskit.classification.classifier import TimeSeriesClassifier
from typing import Optional
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble._forest import ForestClassifier
from sklearn.tree import DecisionTreeClassifier
from .BaseTSF.BaseTimeSeriesForest import BaseTimeSeriesForest, _transform

class TSForestClassifier(BaseTimeSeriesForest, ForestClassifier, TimeSeriesClassifier):
    """Time Series Forest Classifier for univariate time series classification.

    A Time Series Forest is an ensemble of decision trees built on random intervals
    of time series. For each tree, random intervals are selected and features
    (mean, standard deviation, and slope) are calculated. These features are then
    used to build a decision tree.

    Parameters
    ----------
    min_interval : int, default=3
        The minimum length of intervals selected for extracting features.
    n_estimators : int, default=200
        The number of trees in the forest.
    inner_series_length : Optional[int], default=None
        The length of time series to be used. If None, uses full length.
    n_jobs : int, default=1
        The number of jobs to run in parallel for both `fit` and `predict`.
        `-1` means using all processors.
    random_state : int, RandomState instance or None, default=None
        Controls both the randomness of the bootstrapping of the samples used
        when building trees and the sampling of the features to consider when
        looking for the best split at each node.

    Attributes
    ----------
    _feature_types : list
        List of features extracted from intervals: ["mean", "std", "slope"].
    _base_estimator : DecisionTreeClassifier
        Base tree classifier using entropy criterion.
    _tags : dict
        Classifier capabilities, currently supports probability predictions.
    classes_ : ndarray of shape (n_classes,)
        The unique class labels.
    n_classes_ : int
        The number of unique class labels.
    fit_time_ : float
        The time taken to fit the forest.
    estimators_ : list of DecisionTreeClassifier
        The collection of fitted sub-estimators.
    intervals_ : list
        The intervals used for feature extraction in each tree.
    """

    _feature_types = ["mean", "std", "slope"]
    _base_estimator = DecisionTreeClassifier(criterion="entropy")
    _tags = {"capability:predict_proba": True}

    def __init__(
            self,
            min_interval=3,
            n_estimators=200,
            inner_series_length: Optional[int] = None,
            n_jobs=1,
            random_state=None,
    ):
        """Initialize the TSForestClassifier.

        Parameters
        ----------
        min_interval : int, default=3
            The minimum length of intervals selected for extracting features.
        n_estimators : int, default=200
            The number of trees in the forest.
        inner_series_length : Optional[int], default=None
            The length of time series to be used. If None, uses full length.
        n_jobs : int, default=1
            The number of jobs to run in parallel.
        random_state : int, RandomState instance or None, default=None
            Controls random number generation for reproducibility.
        """
        super().__init__(
            min_interval=min_interval,
            n_estimators=n_estimators,
            n_jobs=n_jobs,
            random_state=random_state,
            inner_series_length=inner_series_length,
        )

    def fit(self, X, y, **kwargs):
        """Wrap fit to call BaseClassifier.fit.

        This is a fix to get around the problem with multiple inheritance. The problem
        is that if we just override _fit, this class inherits the fit from the sklearn
        class BaseTimeSeriesForest.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_timestamps)
            The training time series data.
        y : array-like of shape (n_samples,)
            The target values (class labels).
        **kwargs : dict
            Additional parameters passed to BaseClassifier.fit.

        Returns
        -------
        self : object
            The fitted classifier.
        """
        return TSForestClassifier._fit(self, X=X, y=y)

    def predict(self, X, **kwargs) -> np.ndarray:
        """Wrap predict to call BaseClassifier.predict.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_timestamps)
            The input time series data.
        **kwargs : dict
            Additional parameters.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The predicted classes.
        """
        return TSForestClassifier._predict(self, X=X)

    def predict_proba(self, X, **kwargs) -> np.ndarray:
        """Wrap predict_proba to call BaseClassifier.predict_proba.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_timestamps)
            The input time series data.
        **kwargs : dict
            Additional parameters.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            The class probabilities of the input samples.
        """
        return TSForestClassifier._predict_proba(self, X=X)

    def _fit(self, X, y):
        """Internal method to fit the classifier.

        Delegates to BaseTimeSeriesForest._fit for the actual implementation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_timestamps)
            The training time series data.
        y : array-like of shape (n_samples,)
            The target values (class labels).

        Returns
        -------
        self : object
            The fitted classifier.
        """
        BaseTimeSeriesForest._fit(self, X=X, y=y)

    def _predict(self, X) -> np.ndarray:
        """Internal method to predict class labels.

        Uses predict_proba to get probability estimates and returns the class
        with highest probability for each sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_timestamps)
            The input time series data.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The predicted classes.
        """
        proba = self.predict_proba(X)
        return np.asarray([self.classes_[np.argmax(prob)] for prob in proba])

    def _predict_proba(self, X) -> np.ndarray:
        """Internal method to predict class probabilities.

        Parallelly processes each tree in the forest to get probability estimates
        and averages them to get the final probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_timestamps)
            The input time series data.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            The class probabilities of the input samples.
        """
        X = X.squeeze(1)
        y_probas = Parallel(n_jobs=self.n_jobs)(
            delayed(_predict_single_classifier_proba)(
                X, self.estimators_[i], self.intervals_[i]
            )
            for i in range(self.n_estimators)
        )

        output = np.sum(y_probas, axis=0) / (
                np.ones(self.n_classes) * self.n_estimators
        )
        return output

    def _get_fitted_params(self):
        """Get fitted parameters of the classifier.

        Returns additional parameters specific to TSForestClassifier
        along with the base parameters.

        Returns
        -------
        params : dict
            Dictionary with the fitted parameters of the classifier.
            Includes n_classes and fit_time.
        """
        params = super()._get_fitted_params()
        params.update({"n_classes": self.n_classes_, "fit_time": self.fit_time_})
        return params

def _predict_single_classifier_proba(X, estimator, intervals):
    """Predict probability estimates for each class for all cases in X.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_timestamps)
        The input time series data.
    estimator : DecisionTreeClassifier
        The fitted tree classifier.
    intervals : array-like
        The intervals used for feature extraction.

    Returns
    -------
    proba : ndarray of shape (n_samples, n_classes)
        The class probabilities for the input samples.
    """
    Xt = _transform(X, intervals)
    return estimator.predict_proba(Xt)