# Adapted from sktime KNNClassifier
# https://www.sktime.net/en/stable/

import numpy as np

from pytskit.utils.helpers.tools import create_directory
from pytskit.classification.classifier import TimeSeriesClassifier
from pytskit.utils.metrics.distances import pairwise_distance


class OneNNTSClassifier(TimeSeriesClassifier):
    """
    1-Nearest Neighbor Classifier for Time Series Data.

    This classifier utilizes the 1-Nearest Neighbor (1-NN) algorithm for classifying time series data.
    It computes pairwise distances between time series and uses the nearest neighbor for prediction.

    Parameters
    ----------
    distance : str, default='euclidean'
        The distance metric to use for the tree. The default metric is 'euclidean'.
    metric_type : str, default='dissimilarity'
        Type of metric used ('dissimilarity' or 'similarity').
    metric_params : dict, default=None
        Additional keyword arguments for the metric function.
    distance_mtype : str, default=None
        The type of distance measure to be used.
    pass_train_distances : bool, default=False
        Whether to pass training distances to the classifier.
    load_train_mat : str, default=None
        Path to the precomputed training distance matrix.

    Attributes
    ----------
    fit_X : array-like of shape (n_samples, n_features)
        The training input samples.
    _y : array-like of shape (n_samples,)
        The target values (class labels).
    train_dist_mat : array-like of shape (n_samples, n_samples)
        The training distance matrix.
    """

    def __init__(
        self,
        distance="euclidean",
        metric_type='dissimilarity',
        metric_params=None,
        distance_params=None,
        distance_mtype=None,
        pass_train_distances=False,
        load_train_mat = None
    ):
        self.distance = distance
        self.metric_type = metric_type
        self.metric_params = metric_params
        self.distance_mtype = distance_mtype
        self.distance_params = distance_params
        self.pass_train_distances = pass_train_distances
        self.load_train_mat = load_train_mat
        
        print(distance)
        #super.__init__()  

    def fit(self,X,y):
        """
        Train the 1-Nearest Neighbor Classifier using the provided training data.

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
        self.fit_X = X
        dist_mat = self.distance_matrix(X)

        self._y = y

        self.train_dist_mat = dist_mat
        
        return self
    
    def predict(self,X,load_pred_mat=None):
        """
        Predict class labels for samples in X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.
        load_pred_mat : str, default=None
            Path to the precomputed prediction distance matrix.

        Returns
        -------
        array-like of shape (n_samples,)
            The predicted class labels.
        """
        distance = self.distance
        if load_pred_mat is None:
            dist_mat = pairwise_distance(X,self.fit_X,symmetric=False,distance=distance,metric_params=self.metric_params)
        else:
            dist_mat = np.load(load_pred_mat)
        
        if self.metric_type == 'dissimilarity':
            dist_mat = np.nan_to_num(dist_mat,nan=np.inf)
            ind = np.nanargmin(dist_mat,axis=1)
        elif self.metric_type == 'similarity':
            dist_mat = np.nan_to_num(dist_mat,nan=-np.inf)
            ind = np.nanargmax(dist_mat,axis=1)
        
        ind = ind.T
        pred = self._y[ind]
        return pred
    
    def predict_proba(self, X,load_pred_mat=None):
        """
        Predict class probabilities for samples in X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.
        load_pred_mat : str, default=None
            Path to the precomputed prediction distance matrix.

        Returns
        -------
        array-like of shape (n_samples, n_classes)
            The predicted class probabilities.
        """
        distance = self.distance
        distance_params = self.distance_params
        if load_pred_mat is None:
            dist_mat = pairwise_distance(X,self.fit_X,symmetric=False,distance=distance)
        else:
            dist_mat = np.load(load_pred_mat)

        if self.metric_type == 'dissimilarity':
            dist_mat = np.nan_to_num(dist_mat,nan=np.inf)
            ind = np.nanargmin(dist_mat,axis=1)
        elif self.metric_type == 'similarity':
            dist_mat = np.nan_to_num(dist_mat,nan=-np.inf)
            ind = np.nanargmax(dist_mat,axis=1)

        ind = ind.T
        pred = self._y[ind]

        one_hot = np.zeros((pred.shape,self._y.max()+1),dtype=int)
        one_hot[np.arange(pred.size),pred]=1

        return one_hot
    
    def save(self,path = './saved_models/',name='ArrowHead/zscore',X=None):
        """
        Save the distance matrix to the specified path.

        Parameters
        ----------
        path : str, default='./saved_models/'
            The directory where the distance matrix will be saved.
        name : str, default='ArrowHead/zscore'
            The name of the model.
        X : array-like, default=None
            If provided, the test distance matrix will also be saved.
        """
        output_directory = path + 'distance/' + self.distance + '/' + name + '/'

        create_directory(output_directory)

        out_file = output_directory + 'train_dist_mat.npz'     
        np.save(out_file,self.train_dist_mat)

        if X is not None:
            test_dist_mat = pairwise_distance(X,self.fit_X,symmetric=False,distance=self.distance)
            output_directory = path + 'distance/' + self.distance + '/' + name + '/'
            out_file = output_directory  + 'test_dist_mat.npz'
               
            np.save(out_file,test_dist_mat)

    def distance_matrix(self,X,X2=None):
        """
        Compute the distance matrix for the provided samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.
        X2 : array-like of shape (n_samples, n_features), default=None
            The second set of samples. If not provided, distances will be computed within X.

        Returns
        -------
        dist_mat : array-like of shape (n_samples, n_samples)
            The computed distance matrix.
        """
        distance = self.distance
        metric_params = self.metric_params

        dist_mat = pairwise_distance(X,X2,distance=distance,metric_params=metric_params)

        return dist_mat
