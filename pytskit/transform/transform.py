class BaseTransform():
    """
    Base class for all transformation models.
    
    """
    def __init__(self):
        pass
    def fit(self,X,y=None):
        """
        Fit the transformation model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.
        y : array-like of shape (n_samples,), default=None
            The target values (ignored).
        """
        pass
    def transform(self,X):
        """
        Transform input and return a transformed version.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.
        Returns
        -------
        y : array-like of shape (n_samples, n_features)
            The transformed input samples.
        """
        return X
    def fit_transform(self,X,y=None):
        """
        Fit and transform method.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.
        y : array-like of shape (n_samples,), default=None
            The target values (ignored).
        Returns
        -------
        y : array-like of shape (n_samples, n_features)
            The transformed input samples.
        """
        self.fit(X,y)
        X = self.transform(X)
        return X