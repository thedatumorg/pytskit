import math
import numpy as np
from pytskit.transform.transform import BaseTransform

class SlidingWindowSegmenter(BaseTransform):
    """Sliding window segmenter transformer.

    This class is to transform a univariate series into a
    multivariate one by extracting sets of subsequences.
    It does this by firstly padding the time series on either end
    floor(window_length/2) times. Then it performs a sliding
    window of size window_length and hop size 1.

    e.g. if window_length = 3

    S = 1,2,3,4,5, floor(3/2) = 1 so S would be padded as

    1,1,2,3,4,5,5

    then SlidingWindowSegmenter would extract the following:

    (1,1,2),(1,2,3),(2,3,4),(3,4,5),(4,5,5)

    the time series is now a multivariate one.

    Parameters
    ----------
    window_length : int, optional, default=5.
        length of sliding window interval

    Adapted from sktime SlidingWindowSegmenter
    https://www.sktime.net/en/stable/
    """

    def __init__(self, window_length=30):
        self.window_length = window_length
        
    def fit(self,X):
        """
        Fit the transformer to the data.
        
        Parameters
        ----------
        X : numpy array
            Input time series data.
        """
        pass
      
    
    def transform(self,X):
        """
        Transform time series.

        Parameters
        ----------
        X : numpy array of shape [n_channels, n_timepoints]

        Returns
        -------
        Xt: a numpy array of shape [n_timepoints, window_length]
        """
        transformed = self._transform(X[0])
        return transformed
    
    def _transform(self, X):
        """
        Internal method to apply the sliding window transformation.

        Parameters
        ----------
        X : numpy array
            Input time series data.
        
        Returns
        -------
        subsequences : numpy array
            Transformed time series data.
        """
        
        n_timepoints = len(X)

        pad_amnt = math.floor(self.window_length / 2)
        padded_data = np.zeros(n_timepoints + (2 * pad_amnt))

        # Pad both ends of X
        padded_data = np.pad(X, pad_amnt, mode="edge")

        subsequences = np.zeros((n_timepoints, self.window_length))

        # Extract subsequences
        subsequences = self._extract_subsequences(padded_data, n_timepoints)

        return subsequences
    
    def fit_transform(self,X):
        """
        Fit and transform the data.
        
        Parameters
        ----------
        X : numpy array
            Input time series data.
        
        Returns
        -------
        Xt : numpy array
            Transformed time series data.
        """
        return self.transform(X)
    
    def _extract_subsequences(self, instance, n_timepoints):
        """
        Extract a set of subsequences from a list of instances.

        Adopted from -
        https://stackoverflow.com/questions/4923617/efficient-numpy-2d-array-
        construction-from-1d-array/4924433#4924433
        
        Parameters
        ----------
        instance : numpy array
            Padded time series data.
        n_timepoints : int
            Number of time points in the original time series.
        
        Returns
        -------
        subsequences : numpy array
            Extracted subsequences.
        """
        shape = (n_timepoints, self.window_length)
        strides = (instance.itemsize, instance.itemsize)
        return np.lib.stride_tricks.as_strided(instance, shape=shape, strides=strides)
