
class Cluster():
    """
    Base class for clustering-based classifiers extending TimeSeriesClassifier.

    This class serves as a base for clustering models, inheriting the
    structure of TimeSeriesClassifier and adjusting for unsupervised tasks.
    """
    def __init__(self,output_directory:str):
        self.output_directory = output_directory

        self.name = "TimeSeriesClusterer"

    def fit(self, X, **kwargs):
        """
        Fit the clustering model to the data without labels.

        Parameters
        ----------
        **kwargs
        X : numpy.ndarray
            The input data array of shape (n_samples, n_features).
        """
        raise NotImplementedError("Subclasses should implement this method.")

    def predict(self, X):
        """
        Predict clustering labels for the data.

        Parameters
        ----------
        X : numpy.ndarray
            The input data array of shape (n_samples, n_features).

        Returns
        -------
        array-like of shape (n_samples,)
            Cluster labels for each data point.
        """
        raise NotImplementedError("Subclasses should implement this method.")
