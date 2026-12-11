import numpy as np
import pandas as pd

from scipy.stats import zscore

'''
Time Series Data Module for managing training with PytorchLightning

Data Format:

(N,C,T)

N: Number of samples
C: Number of channels (univariate = 1, multivariate > 1)
T: Number of timepoints

'''

class ZNormalizer():
    """
    Z-Normalization for time series data.

    This normalizer scales data to have a mean of 0 and a standard deviation of 1.

    Attributes
    ----------
    mean : float
        Mean value for normalization.
    std : float
        Standard deviation for normalization.
    """
    def __init__(self,mean=0,std=1):
        self.mean = mean
        self.std = std

    def transform(self,X):
        """
        Apply Z-normalization to the data.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        z = (X - self.mean) / self.std
        return z
        
    def fit(self,X):
        """
        Compute the mean and standard deviation for normalization.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        self : object
            Fitted normalizer.
        """
        self.mean = np.mean(X,axis=(0,2), keepdims=True)
        self.std = np.std(X,axis=(0,2), keepdims=True)

        return self
    
    def fit_transform(self,X):
        """
        Fit to data, then transform it.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        self.fit(X)
        z = self.transform(X)
        return z 

class MinMaxNormalizer():
    """
    Min-Max Normalization for time series data.

    This normalizer scales data to a specified range [min, max].

    Attributes
    ----------
    min : float
        Minimum value for normalization.
    max : float
        Maximum value for normalization.
    """
    def __init__(self,min=0,max=0):
        self.min = min
        self.max = max
    def transform(self,X):
        """
        Apply Min-Max normalization to the data.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        z = (X -self.min) / (self.max - self.min)
        return z
    def fit(self,X):
        """
        Compute the min and max values for normalization.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        self : object
            Fitted normalizer.
        """
        self.min = np.min(X,axis=(0,2),keepdims=True)
        self.max = np.max(X,axis=(0,2),keepdims=True)
        
        return self

    def fit_transform(self,X):
        """
        Fit to data, then transform it.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        self.fit(X)
        z = self.transform(X)
        return z 

class MeanNormalizer():
    """
    Mean Normalization for time series data.

    This normalizer scales data to have a specified mean.

    Attributes
    ----------
    mean : float
        Mean value for normalization.
    min : float
        Minimum value in the data.
    max : float
        Maximum value in the data.
    """
    def __init__(self,mean=0,min=0,max=0):
        self.mean = mean
        self.min = min
        self.mean = mean
    def transform(self,X):
        """
        Apply mean normalization to the data.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        z = (X - self.mean) / (self.max - self.min)
        return z

    def fit(self,X):
        """
        Compute the mean, min, and max values for normalization.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        self : object
            Fitted normalizer.
        """
        self.mean = np.mean(X,axis=(0,2),keepdims=True)
        self.min = np.min(X,axis=(0,2),keepdims=True)
        self.max = np.max(X,axis=(0,2),keepdims=True)

        return self

    def fit_transform(self,X):
        """
        Fit to data, then transform it.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        self.fit(X)
        z = self.transform(X)
        return z 

class MedianNormalizer():
    """
    Median Normalization for time series data.

    This normalizer scales data by the median value.

    Attributes
    ----------
    median : float
        Median value for normalization.
    """
    def __init__(self,median=0):
        self.median=median
    def transform(self,X):
        """
        Apply median normalization to the data.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        z = X / self.median
        return z

    def fit(self,X):
        """
        Compute the median value for normalization.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        self : object
            Fitted normalizer.
        """
        self.median = np.median(X,axis=(0,2),keepdims=True)

    def fit_transform(self,X):
        """
        Fit to data, then transform it.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        self.fit(X)
        z = self.transform(X)
        return z 
    
class UnitNormalizer():
    """
    Unit Normalization for time series data.

    This normalizer scales data to unit norm.
    """
    def __init__(self):
        pass
    def transform(self,X):
        """
        Apply unit normalization to the data.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        z = X / np.linalg.norm(X,axis=(0,2),keepdims=True)
        return z

    def fit(self,X):
        """Fit method for compatibility, does nothing."""
        pass

    def fit_transform(self,X):
        """
        Fit to data, then transform it.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        self.fit(X)
        z = self.transform(X)
        return z

def sigmoid(x):
    """
    Sigmoid function.

    Parameters
    ----------
    x : array-like
        Input data.

    Returns
    -------
    z : array-like
        Output of the sigmoid function.
    """
    z = 1/(1 + np.exp(-x))
    return z

class SigmoidNormalizer():
    """
    Sigmoid Normalization for time series data.

    This normalizer applies the sigmoid function to scale data.
    """
    def __init__(self):
        pass
    def transform(self,X):
        """
        Apply sigmoid normalization to the data.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        z = sigmoid(X)
        return z

    def fit(self,X):
        """Fit method for compatibility, does nothing."""
        pass

    def fit_transform(self,X):
        """
        Fit to data, then transform it.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        self.fit(X)
        z = self.transform(X)
        return z

def tanh(x):
    """
    Hyperbolic tangent function.

    Parameters
    ----------
    x : array-like
        Input data.

    Returns
    -------
    z : array-like
        Output of the tanh function.
    """
    z = (np.exp(2*x) - 1) / (np.exp(2*x) + 1)
    return z

class TanhNormalizer():
    """
    Tanh Normalization for time series data.

    This normalizer applies the tanh function to scale data.
    """
    def __init__(self):
        pass
    def transform(self,X):
        """
        Apply tanh normalization to the data.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        z = np.tanh(X)
        return z

    def fit(self,X):
        """Fit method for compatibility, does nothing."""
        pass

    def fit_transform(self,X):
        """
        Fit to data, then transform it.

        Parameters
        ----------
        X : array-like
            The input data.

        Returns
        -------
        z : array-like
            The normalized data.
        """
        self.fit(X)
        z = self.transform(X)
        return z

normalization_methods = {
    'zscore':ZNormalizer,
    'minmax':MinMaxNormalizer,
    'median':MedianNormalizer,
    'mean':MeanNormalizer,
    'unit':UnitNormalizer,
    'sigmoid':SigmoidNormalizer,
    'tanh':TanhNormalizer
}
    
def create_normalizer(name='zscore',X=None):
    """
    Create a normalizer and optionally fit and transform data.

    Parameters
    ----------
    name : str, default='zscore'
        Name of the normalization method.
    X : array-like or None, default=None
        The input data. If provided, the normalizer is fitted and the data is transformed.

    Returns
    -------
    norm : object
        The created normalizer.
    X_transform : array-like or None
        The transformed data if X is provided, otherwise None.
    """
    norm = normalization_methods[name]()

    if X is not None:
        X_transform = norm.fit_transform(X)
        return norm, X_transform
    else:
        return norm