"""Hydra+Multirocket Classifier"""

from pytskit._not_included import require_model
import numpy as np
import torch
from sklearn.linear_model import RidgeClassifierCV, LogisticRegressionCV
from pytskit.classification.randomized_kernels.randomized_kernel_classifier import RandomizedKernelClassifier
from pytskit.classification.randomized_kernels.multirocket.multirocket import MultiRocketClassifier
from pytskit.classification.randomized_kernels.hydra.hydra import HydraClassifier
from pytskit.classification.randomized_kernels.hydra.hydra_torch import SparseScaler

__author__ = ["mkikta"]
__all__ = ["HydraMultirocketClassifier"]

class HydraMultirocketClassifier(RandomizedKernelClassifier):
    """
    Hydra + Multirocket Classifier.
    
    This classifier performs the hydra transform and multirocket transform on time series data,
    concatenates the transformed time series together, and then applies a linear or logistic
    regression classifier.
    
    Parameters
    ----------
    n_kernels_hydra : int, default=8
        number of random convolutional kernels per group for hydra transform.
    n_groups_hydra: int, default=64
        number of groups for hydra transform.
    n_kernels_mr: int, default=50000
        The number of kernels to generate for multirocket transform.
    max_dilations_per_kernel_mr: int, default=32
        The maximum number of dilations to use per kernel for multirocket transform.
    n_jobs : int, default=1
        The number of jobs to run in parallel for multirocket transform.
    random_state : None or int, default = None
    classifier_type: str, default='linear'
        type of classifier to pass the transformed time series. For larger
        datasets, use 'logistic'. Only 'linear' and 'logistic' currently
        supported.

    Attributes
    ----------
    hydra : object
        Hydra classifier.
    scaler : object
        Sparse scaler to be applied before Hydra transform.
    multirocket : object
        Multirocket classifier.
    classifier : object
        The fitted classifier (RidgeClassifierCV or LogisticRegressionCV).
        
    See Also
    --------
    MultiRocketClassifier, HydraClassifier

    References
    ----------
    .. [1] Dempster, Angus and Schmidt, Daniel F and Webb, Geoffrey I,
           "HYDRA: Competing convolutional kernels for fast and accurate time
           series classification", 2022, 
           https://link.springer.com/article/10.1007/s10618-023-00939-3,
           https://arxiv.org/abs/2203.13652
    """

    def __init__(self, n_kernels_hydra=8, n_groups_hydra=64, n_kernels_mr=50000, max_dilations_per_kernel_mr=32, n_jobs=1, classifier_type='linear', random_state=None):
        require_model("Hydra", "MultiRocket")
        self.hydra = HydraClassifier(n_kernels=n_kernels_hydra, n_groups=n_groups_hydra, random_state=random_state)
        self.scaler = SparseScaler()
        self.multirocket = MultiRocketClassifier(n_kernels=n_kernels_mr, max_dilations_per_kernel=max_dilations_per_kernel_mr, n_jobs=n_jobs, random_state=random_state)
        self.classifier_type = classifier_type
        self.random_state = random_state

    def fit(self, X, y, transform_only=False):
        """
        Fit the Hydra + Multirocket classifier to the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The training input samples.
        y : array-like of shape (n_samples,)
            The target values.
        transform_only : bool, default=False
            If True, only fit the Hydra + Multiroocket transformation without training the classifier.

        Returns
        -------
        self : object
            Returns self.
        """

        self.hydra.fit(X, y, transform_only=True)
        self.scaler.fit(self.hydra.transformer(torch.tensor(X).float()))
        self.multirocket.fit(X, y, transform_only=True)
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

        pass

    def transform(self, X):
        """
        Apply the Hydra + Multirocket transformation to the input data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input samples.

        Returns
        -------
        X_transform : array-like of shape (n_samples, n_features)
            The transformed input.
        """

        X_hydra = np.array(self.scaler.transform(self.hydra.transformer(torch.tensor(X).float())))
        X_mr = self.multirocket.transform(X)
        X_transform = np.concatenate((X_hydra, X_mr), axis=1)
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
    