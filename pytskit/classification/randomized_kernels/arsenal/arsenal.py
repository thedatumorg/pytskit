"""Arsenal classifier, a kernel based ensemble of ROCKET classifiers.

This classifier combines RocketClassifier, MinirocketClassifier, and MultiRocketClassifier
using majority voting for predictions and averaging for probability estimates.

Original authors: MatthewMiddlehurst and kachayev
Implementation adapted from https://github.com/sktime/sktime/blob/v0.30.0/sktime/classification/kernel_based/_arsenal.py#L30-L462
"""

__author__ = ["FrankLi"]
__all__ = ["ArsenalClassifier"]

from pytskit._not_included import require_model
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
from pytskit.classification.randomized_kernels.rocket.rocket import RocketClassifier
from pytskit.classification.randomized_kernels.minirocket.minirocket import MinirocketClassifier
from pytskit.classification.randomized_kernels.multirocket.multirocket import MultiRocketClassifier

class ArsenalClassifier(BaseEstimator, ClassifierMixin):
    """An ensemble classifier that combines ROCKET variants for time series classification.
    
    Combines RocketClassifier, MinirocketClassifier, and MultiRocketClassifier using
    majority voting for predictions and averaging for probability estimates.
    
    Parameters
    ----------
    n_kernels : int, default=10000
        The number of kernels to use in each base classifier.
    classifier_type : str, default='linear'
        The type of classifier to use for the final classification step.
    random_state : int or None, default=None
        Seed for random number generation.
    **kwargs : dict
        Additional parameters to pass to the base classifiers.
        
    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The unique class labels.
    classifiers : list
        List of fitted base classifiers (ROCKET variants).
    """

    def __init__(self, n_kernels=10000, classifier_type='linear', random_state=None, **kwargs):
        require_model("MiniRocket", "MultiRocket")
        self.n_kernels = n_kernels
        self.classifier_type = classifier_type
        self.random_state = random_state
        self.classifiers = []

    def fit(self, X, y):
        """Fit the ensemble of ROCKET classifiers.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            Training data. Each sample is a time series.
        y : array-like of shape (n_samples,)
            Target values.
            
        Returns
        -------
        self : object
            Returns self.
            
        Raises
        ------
        ValueError
            If input X is not 3D.
        """
        X = check_array(X, allow_nd=True)
        if X.ndim != 3:
            raise ValueError("ArsenalClassifier expects 3D input data. "
                           "Got %d dimensions instead." % X.ndim)
        
        self.classes_ = unique_labels(y)
        self.X_ = X
        self.y_ = y
        
        # Initialize base classifiers
        rocket = RocketClassifier(n_kernels=self.n_kernels, 
                                classifier_type=self.classifier_type, 
                                random_state=self.random_state)
        minirocket = MinirocketClassifier(n_kernels=self.n_kernels, 
                                        classifier_type=self.classifier_type, 
                                        random_state=self.random_state)
        multirocket = MultiRocketClassifier(n_kernels=self.n_kernels, 
                                          classifier_type=self.classifier_type, 
                                          random_state=self.random_state)
        
        self.classifiers = [rocket, minirocket, multirocket]
        
        # Fit each classifier
        for classifier in self.classifiers:
            classifier.fit(X, y)
            
        return self

    def predict(self, X):
        """Predict class labels for samples in X using majority voting.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The data to predict.
            
        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels.
            
        Raises
        ------
        ValueError
            If input X is not 3D.
        """
        check_is_fitted(self)
        X = check_array(X, allow_nd=True)
        if X.ndim != 3:
            raise ValueError("ArsenalClassifier expects 3D input data. "
                           "Got %d dimensions instead." % X.ndim)
        
        predictions = []
        for classifier in self.classifiers:
            predictions.append(classifier.predict(X))
            
        # Majority voting
        predictions = np.array(predictions)
        majority_vote = np.apply_along_axis(
            lambda x: np.argmax(np.bincount(x)),
            axis=0,
            arr=predictions
        )
        
        return self.classes_[majority_vote]

    def predict_proba(self, X):
        """Predict class probabilities for samples in X by averaging probabilities.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_channels, n_timepoints)
            The data to predict.
            
        Returns
        -------
        y_proba : ndarray of shape (n_samples, n_classes)
            Predicted class probabilities.
            
        Raises
        ------
        ValueError
            If input X is not 3D.
        """
        check_is_fitted(self)
        X = check_array(X, allow_nd=True)
        if X.ndim != 3:
            raise ValueError("ArsenalClassifier expects 3D input data. "
                           "Got %d dimensions instead." % X.ndim)
        
        probas = []
        for classifier in self.classifiers:
            probas.append(classifier.predict_proba(X))
            
        avg_proba = np.mean(probas, axis=0)
        return avg_proba

    def get_params(self, deep=True):
        """Get parameters for this estimator.
        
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
            "classifier_type": self.classifier_type,
            "random_state": self.random_state,
        }

    def set_params(self, **params):
        """Set the parameters of this estimator.
        
        Parameters
        ----------
        **params : dict
            Estimator parameters.
            
        Returns
        -------
        self : object
            Returns self.
        """
        for parameter, value in params.items():
            setattr(self, parameter, value)
        return self