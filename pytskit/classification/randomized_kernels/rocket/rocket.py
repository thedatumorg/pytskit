"""Rocket Classifier"""

# Original authors MatthewMiddlehurst and kachayev
# Implementation adapted from https://github.com/sktime/sktime

__author__ = ["FrankLi"]
__all__ = ["RocketClassifier"]

from pytskit.classification.randomized_kernels.randomized_kernel_classifier import RandomizedKernelClassifier
import numpy as np
from .rocket_numba import _generate_kernels, _apply_kernels
from sklearn.linear_model import RidgeClassifierCV, LogisticRegressionCV

class RocketClassifier(RandomizedKernelClassifier):
    """
    RandOm Convolutional KErnel Transform (ROCKET) Classifier.

    ROCKET generates random convolutional kernels, including random length and
    dilation. It transforms the time series with multiple features per kernel,
    typically including global max pooling and proportion of positive values.

    Parameters
    ----------
    n_kernels : int, default=10000
        Number of random convolutional kernels to generate.
    lengths : list of int, default=[7, 9, 11]
        List of kernel lengths to use.
    n_jobs : int, default=1
        The number of jobs to run in parallel for `transform`. 
        ``-1`` means use all processors.
    random_state : int or None, default=None
        Seed for random number generation.
    classifier_type : str, default='linear'
        Type of classifier to use. Options are 'linear' or 'logistic'.
    max_dilations_per_kernel : int, default=32
        Maximum number of dilations to use per kernel.
    n_features_per_kernel : int, default=4
        Number of features to generate per kernel.
    use_multivariate : str, default="auto"
        Whether to use the multivariate version of ROCKET.

    Attributes
    ----------
    kernels : array-like
        Generated kernels after fitting.
    classifier : object
        The underlying classifier (RidgeClassifierCV or LogisticRegressionCV).

    Methods
    -------
    fit(X, y, transform_only=False)
        Fit the model to the data.
    transform(X)
        Transform the input data using the fitted kernels.
    predict(X)
        Predict class labels for the input data.
    predict_proba(X)
        Predict class probabilities for the input data.

    References
    ----------
    .. [1] Tan, Chang Wei and Dempster, Angus and Bergmeir, Christoph
       and Webb, Geoffrey I,
       "ROCKET: Exceptionally fast and accurate time series
       classification using random convolutional kernels", 2020,
       https://link.springer.com/article/10.1007/s10618-020-00701-z,
       https://arxiv.org/abs/1910.13051
    """

    def __init__(
            self,
            n_kernels=10000,
            lengths=[7,9,11],
            n_jobs=1,
            random_state=None,
            classifier_type='linear',
            max_dilations_per_kernel=32,
            n_features_per_kernel=4,
            use_multivariate="auto"
        ):
        self.n_kernels = n_kernels
        self.lengths = lengths
        self.n_jobs = n_jobs
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.n_features_per_kernel = n_features_per_kernel
        self.use_multivariate = use_multivariate
        self.random_state = random_state if isinstance(random_state, int) else None
        self.classifier_type = classifier_type
        self.kernels = None

    def generate_kernels(self, X):
        """
        Generate random convolutional kernels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input time series data.

        Returns
        -------
        array-like
            Generated kernels.
        """
        _, n_channels, n_timepoints = X.shape
        return _generate_kernels(n_timepoints, self.n_kernels, n_channels, self.random_state)

    def fit(self, X, y, transform_only=False):
        """
        Fit the model to the data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input time series data.
        y : array-like of shape (n_samples,)
            The target values.
        transform_only : bool, default=False
            If True, only fit the kernel transformation without training the classifier.

        Returns
        -------
        self : object
            Returns self.
        """
        X = self._check_input(X)
        self.kernels = self.generate_kernels(X)
        X_transform = _apply_kernels(X.astype(np.float32), self.kernels)

        if not transform_only:
            if self.classifier_type == 'linear':
                self.classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
            elif self.classifier_type == 'logistic':
                self.classifier = LogisticRegressionCV()
            self.classifier.fit(X_transform, y)

        return self

    def transform(self, X):
        """
        Transform the input data using the fitted kernels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input time series data.

        Returns
        -------
        array-like
            The transformed data.
        """
        X = self._check_input(X)
        if not hasattr(self, 'kernels'):
            raise AttributeError("Kernels have not been generated. Call fit() first.")
        return _apply_kernels(X.astype(np.float32), self.kernels)

    def predict(self, X):
        """
        Predict class labels for the input data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input time series data.

        Returns
        -------
        array-like
            Predicted class labels.
        """
        return self.classifier.predict(self.transform(X))

    def predict_proba(self, X):
        """
        Predict class probabilities for the input data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input time series data.

        Returns
        -------
        array-like
            Predicted class probabilities.
        """
        return self.classifier.predict_proba(self.transform(X))

    @staticmethod
    def _check_input(X):
        """
        Check and prepare the input data.

        Parameters
        ----------
        X : array-like
            The input time series data.

        Returns
        -------
        array-like
            The prepared input data.

        Raises
        ------
        ValueError
            If the input is not a 2D or 3D array.
        """
        if X.ndim == 2:
            return X.reshape((X.shape[0], 1, X.shape[1]))
        elif X.ndim == 3:
            return X
        else:
            raise ValueError("Input X should be 2D or 3D array.")

    def get_params(self, deep=True):
        """
        Get parameters for this estimator.

        Parameters
        ----------
        deep : bool, default=True
            If True, will return the parameters for this estimator and
            contained subobjects that are estimators.

        Returns
        -------
        params : dict
            Parameter names mapped to their values.
        """
        return {
            "n_kernels": self.n_kernels,
            "max_dilations_per_kernel": self.max_dilations_per_kernel,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
            "classifier_type": self.classifier_type,
        }

    def set_params(self, **params):
        """
        Set the parameters of this estimator.

        Parameters
        ----------
        **params : dict
            Estimator parameters.

        Returns
        -------
        self : object
            Estimator instance.
        """
        for parameter, value in params.items():
            setattr(self, parameter, value)
        return self