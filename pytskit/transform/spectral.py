import numpy as np
from numba import int64, jit, prange

from pytskit.transform.transform import BaseTransform

# Adapted from sktime RandomIntervalSpectralEnsemble
# https://www.sktime.net/en/stable/

__author__ = ["MarkKikta"]

class ACF(BaseTransform):
    """Autocorrelation function transform.

    currently calculated using standard stats method. We could use inverse of power
    spectrum, especially given we already have found it, worth testing for speed and
    correctness. HOWEVER, for long series, it may not give much benefit, as we do not
    use that many ACF terms.

    Parameters
    ----------
    max_lag : int
        The number of ACF terms to find.
    """
    
    def __init__(self, max_lag):
        self.max_lag = max_lag
    
    def fit(self,X):
        """
        Fit method for compatibility, does nothing.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.
        """
        pass
    
    def transform(self, X):
        """
        Transform method to calculate ACF.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        y : array-like of shape (n_samples, max_lag)
            The ACF terms for the input samples.
        """
        return _acf(self.max_lag, X)
    
    def fit_transform(self,X):
        """
        Fit and transform method to calculate ACF.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        y : array-like of shape (n_samples, max_lag)
            The ACF terms for the input samples.
        """
        return self.transform(X)
    
@jit(parallel=True,cache=True,nopython=True)
def _acf(max_lag, X):
    """
    Transform X and return a transformed version.

    Parameters
    ----------
    x : array-like shape = [n_timepoints]
    max_lag: int
        The number of ACF terms to find.

    Returns
    -------
    y : array-like shape = [max_lag]
    """ 
    y = np.empty(max_lag)
    length = len(X)
    for lag in prange(1, max_lag + 1):
        # Do it ourselves to avoid zero variance warnings
        lag_length = length - lag
        x1, x2 = X[:-lag], X[lag:]
        s1 = np.sum(x1)
        s2 = np.sum(x2)
        m1 = s1 / lag_length
        m2 = s2 / lag_length
        ss1 = np.sum(x1 * x1)
        ss2 = np.sum(x2 * x2)
        v1 = ss1 - s1 * m1
        v2 = ss2 - s2 * m2
        v1_is_zero, v2_is_zero = v1 <= 1e-9, v2 <= 1e-9
        if v1_is_zero and v2_is_zero:  # Both zero variance,
            # so must be 100% correlated
            y[lag - 1] = 1
        elif v1_is_zero or v2_is_zero:  # One zero variance
            # the other not
            y[lag - 1] = 0
        else:
            y[lag - 1] = np.sum((x1 - m1) * (x2 - m2)) / np.sqrt(v1 * v2)

    return y
       
class PowerSpectrum(BaseTransform):
    """Power spectrum transformer.

    Power spectrum transform, currently calculated using np function.
    It would be worth looking at ff implementation, see difference in speed
    to java.

    Parameters
    ----------
    sign : {-1, 1}, default = 1
    n : int, default=None
    pad : str or function, default='mean'
        controls the mode of the pad function
        see numpy.pad for more details
        https://numpy.org/doc/stable/reference/generated/numpy.pad.html
    """
    def __init__(self, sign=1, n=None, pad="mean"):
        self.sign = sign
        self.n = n
        self.pad = pad
    
    def fit(self,X):
        """
        Fit method for compatibility, does nothing.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.
        """
        pass
        
    def transform(self,X):
        """
        Transform method to calculate the power spectrum.

        Parameters
        ----------
        X : array-like of shape (n_timepoints,)
            The input time series.

        Returns
        -------
        y : array-like of shape (n_timepoints / 2,)
            The power spectrum of the input time series.
        """
        n = self.n
        x_len = X.shape[-1]
        x_is_1d = X.ndim == 1
        # pad or slice series if length is not of power of 2 or n is specified
        if x_len & (x_len - 1) != 0 or n:
            # round n (or the length of x) to next power of 2
            # when n is not specified
            if not n:
                n = _round_to_nearest_power_of_two(x_len)
                # pad series up to n when n is larger otherwise slice series up to n
            if n > x_len:
                pad_length = (0, n - x_len) if x_is_1d else ((0, 0), (0, n - x_len))
                x_in_power_2 = np.pad(X, pad_length, mode=self.pad)
            else:
                x_in_power_2 = X[:n] if x_is_1d else X[:, :n]
        else:
            x_in_power_2 = X
        # use sign to determine inverse or normal fft
        # using the norm in numpy fft function
        # backward = normal fft, forward = inverse fft (divide by n after fft)
        # note: use the following code when upgrade numpy to 1.20
        # norm = "backward" if sign > 0 else "forward"
        # fft = np.fft.rfft(x_in_power_2, norm=norm)
        if self.sign < 0:
            x_in_power_2 /= n
        fft = np.fft.rfft(x_in_power_2)
        fft = fft[:-1] if x_is_1d else fft[:, :-1]
        return np.abs(fft)
    
    def fit_transform(self,X):
        """
        Fit and transform method to calculate the power spectrum.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        y : array-like of shape (n_timepoints / 2,)
            The power spectrum of the input samples.
        """
        return self.transform(X)
    
@jit("int64(int64)", cache=True, nopython=True)
def _round_to_nearest_power_of_two(n):
    """
    Round a number to the nearest power of two.

    Parameters
    ----------
    n : int
        The input number.

    Returns
    -------
    int
        The nearest power of two.
    """
    return int64(1 << round(np.log2(n)))