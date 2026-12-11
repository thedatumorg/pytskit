import math
import numpy as np

from pytskit.transform.transform import BaseTransform


class PAA(BaseTransform):
    """Piecewise Aggregate Approximation transformer (PAA).

    (PAA) Piecewise Aggregate Approximation Transformer, as described in
    Eamonn Keogh, Kaushik Chakrabarti, Michael Pazzani, and Sharad Mehrotra.
    Dimensionality reduction for fast similarity search in large time series
    databases.
    Knowledge and information Systems, 3(3), 263-286, 2001.
    For each series reduce the dimensionality to num_intervals, where each
    value is the mean of values in
    the interval.
    
    Parameters
    ----------
    num_intervals   : int, dimension of the transformed data (default=5), 
    assumed to divide n_timepoints.
    
    Adapted from sktime PAA
    https://www.sktime.net/en/stable/
    """

    # assume n_intervals divides n_timepoints
    def __init__(self, n_intervals=5):
        self.n_intervals = n_intervals
        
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
        Transform data.

        Parameters
        ----------
        X : numpy array of shape [n_channels, n_timepoints]

        Returns
        -------
        Xt: numpy array of shape [n_channels, n_intervals]
        """
        n_series, n_timepoints = X.shape
        flattened = X.flatten()
        intervals = np.split(flattened, self.n_intervals * n_series)
        paa = np.mean(intervals, axis=1)
        return paa.reshape(n_series, self.n_intervals)
    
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


class DWT(BaseTransform):
    """Discrete Wavelet Transform transformer.

    Performs the Haar wavelet transformation on a time series.

    Parameters
    ----------
    num_levels : int, number of levels to perform the Haar wavelet
                 transformation (default=3).
                 
    Adapted from sktime DWTTransformer
    https://www.sktime.net/en/stable/
    """
    def __init__(self, n_levels=3):
        self.n_levels=n_levels
        
    def fit(self,X):
        """
        Fit the transformer to the data.
        
        Parameters
        ----------
        X : numpy array
            Input time series data.
        """
        pass
       
    def transform(self, X):
        """
        Transform X and return a transformed version.

        Parameters
        ----------
        X : numpy array of shape [n_channels, n_timepoints]

        Returns
        -------
        Xt: numpy array of shape [n_channels, n_coeffs]
        """
        n_levels = self.n_levels
        res = []
        for series in X:
            if n_levels == 0:
                np.append(res, series)
            else:
                coeffs = np.empty(0)
                current = series
                approx = None
                for _ in range(n_levels):
                    approx = self._get_approx_coefficients(current)
                    wav_coeffs = self._get_wavelet_coefficients(current)
                    current = approx
                    wav_coeffs = np.flip(wav_coeffs)
                    coeffs = np.append(coeffs, wav_coeffs)
                approx = np.flip(approx)
                coeffs = np.append(coeffs, approx)
                coeffs = np.flip(coeffs)
                res.append(coeffs)
        return np.array(res)
    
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
    
    # Compute the approximation coefficients of the Haar wavelet transform.
    def _get_approx_coefficients(self, X):
        """
        Compute the approximation coefficients of the Haar wavelet transform.
        
        Parameters
        ----------
        X : numpy array
            Input time series data.
        
        Returns
        -------
        new : list
            Approximation coefficients.
        """
        new = []
        if len(X) == 1:
            return [X[0]]
        for i in range(math.floor(len(X) / 2)):
            new.append((X[2 * i] + X[2 * i + 1]) / math.sqrt(2))
        return new
    
    # Compute the detail coefficients of the Haar wavelet transform.
    def _get_wavelet_coefficients(self, X):
        """
        Compute the detail coefficients of the Haar wavelet transform.
        
        Parameters
        ----------
        X : numpy array
            Input time series data.
        
        Returns
        -------
        new : list
            Detail coefficients.
        """
        new = []
        if len(X) == 1:
            return [X[0]]
        for i in range(math.floor(len(X) / 2)):
            new.append((X[2 * i] - X[2 * i + 1]) / math.sqrt(2))
        return new
        

class Slope(BaseTransform):
    """Slope-by-segment transformer.

    Class to perform the Slope transformation on a time series
    dataframe. It splits a time series into num_intervals segments.
    Then within each segment, it performs a total least
    squares regression to extract the gradient of the segment.

    Parameters
    ----------
    num_intervals : int, number of equal segments to split the time series 
                    into (default=5), assumed to divide n_timepoints.
                    
    Adapted from sktime SlopeTransformer
    https://www.sktime.net/en/stable/
    """
    
    # assume n_intervals divides n_timepoints
    def __init__(self, n_intervals=5):
        self.n_intervals = n_intervals
        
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
        Transform X and return a transformed version.

        Parameters
        ----------
        X : numpy array of shape [n_channels, n_timepoints]

        Returns
        -------
        Xt: numpy array of shape [n_channels, n_intervals]
        """
        n_series, n_timepoints = X.shape
        flattened = X.flatten()
        intervals = np.split(flattened, self.n_intervals * n_series)
        slopes = np.array([self._get_gradient(interval) for interval in intervals])
        return slopes.reshape(n_series, self.n_intervals)
    
    def fit_transform(self,X):
        """
        Transform X and return a transformed version.

        Parameters
        ----------
        X : numpy array of shape [n_channels, n_timepoints]

        Returns
        -------
        Xt: numpy array of shape [n_channels, n_intervals]
        """
        return self.transform(X)
    
    def _get_gradient(self, Y):
        """
        Get gradient of lines.

        Function to get the gradient of the line of best fit given a
        section of a time series.

        Equation adopted from:
        real-statistics.com/regression/total-least-squares

        Parameters
        ----------
        Y : a numpy array of shape = [interval_size]

        Returns
        -------
        m: an int corresponding to the gradient of the best fit line.
        """
        # Create a list that contains 1,2,3,4,...,len(Y) for the x coordinates.
        X = [(i + 1) for i in range(len(Y))]

        # Calculate the mean of both lists
        meanX = np.mean(X)
        meanY = np.mean(Y)

        # Calculate the list (yi-mean(y))^2
        yminYbar = [(y - meanY) ** 2 for y in Y]
        # Calculate the list (xi-mean(x))^2
        xminXbar = [(x - meanX) ** 2 for x in X]

        # Sum them to produce w.
        w = sum(yminYbar) - sum(xminXbar)

        # Calculate the list (xi-mean(x))*(yi-mean(y))
        temp = []
        for x in range(len(X)):
            temp.append((X[x] - meanX) * (Y[x] - meanY))

        # Sum it and multiply by 2 to calculate r
        r = 2 * sum(temp)

        if r == 0:
            # remove nans
            m = 0
        else:
            # Gradient is defined as (w+sqrt(w^2+r^2))/r
            m = (w + math.sqrt(w**2 + r**2)) / r

        return m
    

class Derivative(BaseTransform):
    """ Derivative transformer.
                    
    Adapted from sktime DerivativeSlopeTransformer
    https://www.sktime.net/en/stable/
    """
    
    def __init__(self):
        pass
    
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
        Transform X and return a transformed version.

        Parameters
        ----------
        X : numpy array of shape [n_channels, n_timepoints]

        Returns
        -------
        Xt: numpy array of shape [n_channels, n_timepoints]
        """
        ders = [self._get_der(series) for series in X]
        return np.array(ders)
    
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
    
    def _get_der(self, X):
        """
        Compute the derivative of the time series.

        Parameters
        ----------
        X : numpy array
            Input time series data.
        
        Returns
        -------
        der : numpy array
            Derivative of the time series.
        """
        der = []
        for i in range(1, len(X) - 1):
            der.append(((X[i] - X[i - 1]) + ((X[i + 1] - X[i - 1]) / 2)) / 2)
        return np.array([der[0]] + der + [der[-1]])


class HOG1D(BaseTransform):
    """Histogram of Oriented Gradients transformer (HOG1D).

    This class is to calculate the HOG1D transform of a
    dataframe of time series data. Works by splitting
    the time series num_intervals times, and calculate
    a histogram of oriented gradients within each interval.

    Parameters
    ----------
    num_intervals : int, length of interval (default=2), assumed to divide n_timepoints.
    num_bins : int, num bins in the histogram (default=8).
    scaling_factor : float, a constant that is multiplied to modify the distribution (default=0.1).
                        
    Adapted from sktime HOG1DTransformer
    https://www.sktime.net/en/stable/
    """
    
    # assume n_intervals divide n_timepoints
    def __init__(self, n_intervals=2, n_bins=8, scaling_factor=0.1):
        self.n_intervals = n_intervals
        self.n_bins = n_bins
        self.scaling_factor = scaling_factor
    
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
        Transform X and return a transformed version.
 
        Parameters
        ----------
        X : numpy array of shape [n_channels, n_timepoints]

        Returns
        -------
        Xt : numpy array of shape [n_channels, n_intervals * n_bins]
        """
        hog1ds = []
        for series in X:
            split = np.split(series, self.n_intervals)
            hog1d = []
            for interval in split:
                hog1d.extend(self._get_hog1d(interval))
            hog1ds.append(hog1d)
            
        return np.array(hog1ds)
    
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

    # Construct the histogram of oriented gradients.
    def _get_hog1d(self, X):
        """
        Construct the histogram of oriented gradients.

        Parameters
        ----------
        X : numpy array
            Input time series data.
        
        Returns
        -------
        histogram : list
            Histogram of oriented gradients.
        """
        
        # First step is to pad the portion on both ends once.
        gradients = [0.0] * (len(X))
        X = np.pad(X, 1, mode="edge")
        histogram = [0.0] * self.n_bins

        # Calculate the gradients of each element
        for i in range(1, len(X) - 1):
            gradients[(i - 1)] = self.scaling_factor * 0.5 * (X[(i + 1)] - X[(i - 1)])

        # Calculate the orientations
        orients = [math.degrees(math.atan(x)) for x in gradients]

        # Calculate the boundaries of the histogram
        hisBoundaries = [
            -90 + (180 / self.n_bins) + ((180 / self.n_bins) * x)
            for x in range(self.n_bins)
        ]

        # Construct the histogram
        for x in range(len(orients)):
            orientToAdd = orients[x]
            for y in range(len(hisBoundaries)):
                if orientToAdd <= hisBoundaries[y]:
                    histogram[y] += 1.0
                    break

        return histogram
    
shape_descriptor_methods = {
    'raw':BaseTransform,
    'paa':PAA,
    'dwt':DWT,
    'slope':Slope,
    'derivative':Derivative,
    'hog1d':HOG1D
}
    

def create_shape_descriptor(name='raw',X=None, descriptor_params=None):
    """
    Create a shape descriptor.

    Parameters
    ----------
    name: string, name of the descriptor to be created (default='raw').
    X: a numpy array of shape [n_channels, n_timepoints] to fit_transform the
          shape descriptor on (default=None).
    descriptor_params: dict, parameters for the shape descriptor (default=None).

    Returns
    -------
    shape_descriptor: the created shape descriptor.
    Xt : the transformed dataset.
    """
    
    if descriptor_params is None:
        shape_descriptor = shape_descriptor_methods[name]()
    else:
        shape_descriptor = shape_descriptor_methods[name](**descriptor_params)

    if X is not None:
        X_transform = shape_descriptor.fit_transform(X)
        return shape_descriptor, X_transform
    else:
        return shape_descriptor
    