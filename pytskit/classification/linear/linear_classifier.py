from pytskit.classification.classifier import TimeSeriesClassifier
from sklearn.linear_model import RidgeClassifier

class Ridge(TimeSeriesClassifier):
    """
    Ridge Classifier for Time Series Data.

    This classifier utilizes Ridge regression for classifying time series data. This classifier first
    converts the target values into {-1, 1} and then treats the problem as a regression task.


    Parameters
    ----------
    alpha : float, default=1.0
        Regularization strength; must be a positive float.
        Regularization improves the conditioning of the problem and reduces the variance of the estimates.
        Larger values specify stronger regularization.
    fit_intercept : bool, default=True
        Whether to calculate the intercept for this model. If set to False, no intercept will be used in calculations.

    Attributes
    ----------
    clf : sklearn.linear_model.RidgeClassifier
        The Ridge Classifier instance from scikit-learn.
    """

    def __init__(self,alpha=1.0,fit_intercept=True):
        self.clf = RidgeClassifier(alpha=alpha,fit_intercept=fit_intercept)
    
    def fit(self,X,y):
        """
        Train the Ridge Classifier using the provided training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.
        y : array-like of shape (n_samples,)
            The target values (class labels).

        Returns
        -------
        self : object
            Fitted estimator.
        """
        # Reshape X if it's 3D to 2D
        if X.ndim == 3:
            n_samples, n_timesteps, n_features = X.shape
            X = X.reshape(n_samples, n_timesteps * n_features)

        self.clf.fit(X,y)
    
    def predict(self,X):
        """
        Predict class labels for samples in X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        array-like of shape (n_samples,)
            The predicted class labels.
        """
        # Reshape X if it's 3D to 2D
        if X.ndim == 3:
            n_samples, n_timesteps, n_features = X.shape
            X = X.reshape(n_samples, n_timesteps * n_features)

        return self.clf.predict(X)  # This line now returns the prediction results
