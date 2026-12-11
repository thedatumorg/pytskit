"""
MINImally RandOm Convolutional KErnel Transform (MiniRocket).

MiniRocket [1]_ is an almost deterministic version of Rocket. If creates
convolutions of length of 9 with weights restricted to two values, and uses 84 fixed
convolutions with six of one weight, three of the second weight to seed dilations.
MiniRocket is for unviariate time series only.  Use class MiniRocketMultivariate
for multivariate time series.

Parameters
----------
num_kernels : int, default=10,000
    number of random convolutional kernels.
max_dilations_per_kernel : int, default=32
    maximum number of dilations per kernel.
n_jobs : int, default=1
    The number of jobs to run in parallel for `transform`. ``-1`` means using all
    processors.
random_state : None or int, default = None

References
----------
.. [1] Dempster, Angus and Schmidt, Daniel F and Webb, Geoffrey I,
    "MINIROCKET: A Very Fast (Almost) Deterministic Transform for Time Series
    Classification",2020,
    https://dl.acm.org/doi/abs/10.1145/3447548.3467231,
    https://arxiv.org/abs/2012.08791
"""

from pytskit._not_included import require_model
import numpy as np

from sklearn.linear_model import RidgeClassifierCV,LogisticRegressionCV

from pytskit.classification.randomized_kernels.randomized_kernel_classifier import RandomizedKernelClassifier
from pytskit.classification.randomized_kernels.minirocket.minirocket_numba import fit,transform
from pytskit.classification.randomized_kernels.minirocket.minirocket_multivariate_numba import fit as fit_multi
from pytskit.classification.randomized_kernels.minirocket.minirocket_multivariate_numba import transform as transform_multi

class MinirocketClassifier(RandomizedKernelClassifier):
    """
    MinirocketClassifier for time series classification using the MiniRocket algorithm.

    This classifier implements the MiniRocket algorithm, which is an efficient method
    for time series classification. It can handle both univariate and multivariate
    time series data.

    Parameters
    ----------
    n_kernels : int, default=10000
        The number of kernels to use. Will be rounded down to the nearest multiple of 84.
    max_dilations_per_kernel : int, default=32
        The maximum number of dilations per kernel.
    n_jobs : int, default=1
        The number of jobs to run in parallel for `transform`.
    random_state : int or None, default=None
        Seed for random number generation.
    classifier_type : str, default='linear'
        The type of classifier to use. Can be 'linear' for RidgeClassifierCV or
        'logistic' for LogisticRegressionCV.

    Attributes
    ----------
    kernels : array-like
        The generated kernels after fitting.
    classifier : object
        The underlying classifier (RidgeClassifierCV or LogisticRegressionCV).

    """
    def __init__(        
        self,
        n_kernels=10000,
        max_dilations_per_kernel=32,
        n_jobs=1,
        random_state=None,
        classifier_type ='linear'
    ):
        require_model("MiniRocket")
        self.n_kernels = 84 * (n_kernels // 84)
        self.max_dilations_per_kernel = max_dilations_per_kernel

        self.n_jobs = n_jobs
        self.random_state = random_state
        self.classifier_type=classifier_type
    
    def fit(self,X,y,transform_only = False):
        """
        Fit the MinirocketClassifier to the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The training input samples.
        y : array-like of shape (n_samples,)
            The target values (class labels).
        transform_only : bool, default=False
            If True, only fit the kernels without training the classifier.

        Returns
        -------
        self : object
            Returns self.
        """

        (n_samples,n_channels,n_timepoints) = X.shape
        self.kernels = self.generate_kernels(X)
        

        X_transform = self.transform(X)

        if (not transform_only):
            if self.classifier_type == 'linear':
                self.classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
            elif self.classifier_type == 'logistic':
                self.classifier = LogisticRegressionCV()
            self.classifier.fit(X_transform,y)

        return self

    def generate_kernels(self,X):
        """
        Generate kernels for the MinirocketClassifier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input samples.

        Returns
        -------
        kernels : array-like
            The generated kernels.
        """
        (n_samples,n_channels,n_timepoints) = X.shape
        if n_channels == 1: 
            X_uni = np.squeeze(X,axis=1)
            kernels = fit(X_uni.astype(np.float32),self.n_kernels,self.max_dilations_per_kernel)
        else:
            kernels = fit_multi(X.astype(np.float32),self.n_kernels,self.max_dilations_per_kernel)
            
        return kernels

    def transform(self,X):
        """
        Apply the MiniRocket transform to the input data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input samples.

        Returns
        -------
        X_transform : array-like of shape (n_samples, n_features)
            The transformed input.
        """
        (n_samples,n_channels,n_timepoints) = X.shape

        if n_channels == 1:
            X_uni = np.squeeze(X,axis=1)
            X_transform = transform(X_uni.astype(np.float32),self.kernels)
        else:
            X_transform = transform_multi(X.astype(np.float32),self.kernels)
        return X_transform

    def predict(self,X):
        """
        Predict class labels for samples in X.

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
    
    def predict_proba(self,X):
        """
        Predict class probabilities for samples in X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The input samples.

        Returns
        -------
        y_proba : array-like of shape (n_samples, n_classes)
            The predicted class probabilities.
        """
        X_tranform = self.transform(X)
        return self.classifier.predict_proba(X_tranform)
    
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