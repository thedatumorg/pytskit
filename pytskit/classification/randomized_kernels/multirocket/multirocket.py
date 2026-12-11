"""Multirocket Classifier"""

# Original authors MatthewMiddlehurst and kachayev
# Implementation adapted from https://github.com/sktime/sktime

__author__ = ["FrankLi"]
__all__ = ["MultirocketClassifier"]

from pytskit._not_included import require_model
import numpy as np
from sklearn.linear_model import RidgeClassifierCV, LogisticRegressionCV
from pytskit.classification.randomized_kernels.randomized_kernel_classifier import RandomizedKernelClassifier
from pytskit.classification.randomized_kernels.multirocket.multirocket_numba import fit, transform
from pytskit.classification.randomized_kernels.multirocket.multirocket_multivariate_numba import fit as fit_multi
from pytskit.classification.randomized_kernels.multirocket.multirocket_multivariate_numba import transform as transform_multi

class MultiRocketClassifier(RandomizedKernelClassifier):
    """
    MultiRocket Classifier for time series classification.

    This classifier uses the MultiRocket algorithm to transform time series data
    and then applies a linear or logistic regression classifier.

    Parameters
    ----------
    n_kernels : int, default=50000
        The number of kernels to generate.
    max_dilations_per_kernel : int, default=32
        The maximum number of dilations to use per kernel.
    n_jobs : int, default=1
        The number of jobs to run in parallel.
    random_state : int or None, default=None
        Seed for random number generation.
    classifier_type : {'linear', 'logistic'}, default='linear'
        The type of classifier to use after the MultiRocket transformation.

    Attributes
    ----------
    base_kernels : array-like
        The kernels used for the base (non-gradient) features.
    grad_kernels : array-like
        The kernels used for the gradient features.
    classifier : object
        The fitted classifier (RidgeClassifierCV or LogisticRegressionCV).
    """

    def __init__(
        self,
        n_kernels=50000,
        max_dilations_per_kernel=32,
        n_jobs=1,
        random_state=None,
        classifier_type='linear'
    ):
        require_model("MultiRocket")
        self.n_kernels = n_kernels
        self.max_dilations_per_kernel = max_dilations_per_kernel

        self.base_kernels = None
        self.grad_kernels = None

        self.n_features_per_kernel = 4
        self.num_features = self.n_kernels / 2  # 1 per transformation
        self.num_kernels = int(self.num_features / self.n_features_per_kernel)

        self.n_jobs = n_jobs
        self.random_state = random_state
        self.classifier_type = classifier_type
    
    def fit(self, X, y, transform_only=False):
        """
        Fit the MultiRocket classifier to the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The training input samples.
        y : array-like of shape (n_samples,)
            The target values.
        transform_only : bool, default=False
            If True, only fit the MultiRocket transformation without training the classifier.

        Returns
        -------
        self : object
            Returns self.
        """
        (n_samples, n_channels, n_timepoints) = X.shape

        X_grad = np.diff(X, 1)

        if n_channels == 1:
            X_uni = np.squeeze(X, axis=1)
            X_uni_grad = np.diff(X_uni, 1)
            self.base_kernels = fit(X_uni, self.num_features)
            self.grad_kernels = fit(X_uni_grad, self.num_features)
        else:
            self.base_kernels = fit_multi(X, self.num_features)
            self.grad_kernels = fit_multi(X_grad, self.num_features)

        X_transform = self.transform(X)

        if not transform_only:
            if self.classifier_type == 'linear':
                self.classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
            elif self.classifier_type == 'logistic':
                self.classifier = LogisticRegressionCV()
            self.classifier.fit(X_transform, y)

        return self

    def generate_kernels(self, X):
        """
        Generate kernels for the MultiRocket transformation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input samples.

        Notes
        -----
        This method is currently a placeholder and does not perform any operation.
        """
        (n_samples, n_channels, n_timepoints) = X.shape
        pass

    def transform(self, X):
        """
        Apply the MultiRocket transformation to the input data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input samples.

        Returns
        -------
        X_transform : array-like of shape (n_samples, n_features)
            The transformed input.
        """
        (n_samples, n_channels, n_timepoints) = X.shape

        if n_channels == 1:
            X_uni = np.squeeze(X, axis=1)
            X_uni_grad = np.diff(X_uni, 1)
            X_transform = transform(X_uni, X_uni_grad, self.base_kernels, self.grad_kernels, n_features_per_kernel=4)
        else:
            X_grad = np.diff(X, 1)
            X_transform = transform_multi(X, X_grad, self.base_kernels, self.grad_kernels, n_features_per_kernel=4)
        return X_transform

    def predict(self, X):
        """
        Predict the class labels for the provided data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input samples.

        Returns
        -------
        y_pred : array-like of shape (n_samples,)
            The predicted class labels.
        """
        X_transform = self.transform(X)
        return self.classifier.predict(X_transform)
    
    def predict_proba(self, X):
        """
        Predict class probabilities for the provided data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input samples.

        Returns
        -------
        y_proba : array-like of shape (n_samples, n_classes)
            The predicted class probabilities.

        Notes
        -----
        This method is only available when using logistic regression as the classifier.
        """
        X_transform = self.transform(X)
        return self.classifier.predict_proba(X_transform)
    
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