class TimeSeriesClassifier():
    """
    Base class for time series classifiers.
    """

    def __init__(self, output_directory:str):
        self.output_directory = output_directory

        self.name = "TimeSeriesRegressor"
    def fit(self, x, y):
        """
        Fit the classifier
        """
        pass
    def predict(self, x):
        """
        Inference mode of classifier
        """
        pass
