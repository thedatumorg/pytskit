# Adapted from sktime KNNClassifier
# https://www.sktime.net/en/stable/

import numpy as np

from pytskit.utils.helpers.tools import create_directory
from pytskit.classification.classifier import TimeSeriesClassifier
from pytskit.utils.metrics.distances import pairwise_distance

from sklearn.neighbors import KNeighborsClassifier


class KNeighborsTSClassifier(TimeSeriesClassifier):
    """
    K-Nearest Neighbors Classifier for Time Series Data.

    This classifier utilizes K-Nearest Neighbors (KNN) for classifying time series data.
    It computes pairwise distances between time series and uses these distances to make predictions.

    Parameters
    ----------
    n_neighbors : int, default=1
        Number of neighbors to use by default for k-neighbors queries.
    weights : str or callable, default='uniform'
        Weight function used in prediction. Possible values:
        - 'uniform' : uniform weights. All points in each neighborhood are weighted equally.
        - 'distance' : weight points by the inverse of their distance. in this case, closer neighbors of a query point will have a greater influence than neighbors which are further away.
    algorithm : {'auto', 'ball_tree', 'kd_tree', 'brute'}, default='brute'
        Algorithm used to compute the nearest neighbors.
    distance : str, default='euclidean'
        The distance metric to use for the tree. The default metric is 'euclidean'.
    distance_params : dict, default=None
        Additional keyword arguments for the metric function.
    distance_mtype : str, default=None
        The type of distance measure to be used.
    pass_train_distances : bool, default=False
        Whether to pass training distances to the classifier.
    leaf_size : int, default=30
        Leaf size passed to BallTree or KDTree. This can affect the speed of the construction and query, as well as the memory required to store the tree.
    n_jobs : int or None, default=None
        The number of parallel jobs to run for neighbors search. None means 1.

    Attributes
    ----------
    knn_estimator_ : KNeighborsClassifier
        The underlying scikit-learn KNeighborsClassifier instance.
    """

    def __init__(
        self,
        n_neighbors=1,
        weights="uniform",
        algorithm="brute",
        distance="euclidean",
        distance_params=None,
        distance_mtype=None,
        pass_train_distances=False,
        leaf_size=30,
        n_jobs=None,
    ):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.algorithm = algorithm
        self.distance = distance
        self.distance_params = distance_params
        self.distance_mtype = distance_mtype,
        self.pass_train_distances = pass_train_distances
        self.leaf_size = leaf_size
        self.n_jobs = n_jobs
        
        print(distance)
        #super.__init__()
        self.knn_estimator_ = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            algorithm=algorithm,
            metric="precomputed",
            metric_params=distance_params,
            leaf_size=leaf_size,
            n_jobs=n_jobs,
            weights=weights,
        )    
    def fit(self,X,y):
        """
        Train the K-Neighbors Classifier using the provided training data.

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

        self.train_dist_mat = dist_mat

        dist_mat[dist_mat < 0] = 0
        dist_mat = np.nan_to_num(dist_mat)
        self.knn_estimator_.fit(dist_mat,y)
        
        return self
    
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
        distance = self.distance
        distance_params = self.distance_params
        dist_mat = pairwise_distance(X,self.fit_X,symmetric=False,distance=distance)   

        dist_mat[dist_mat < 0] = 0
        dist_mat = np.nan_to_num(dist_mat)
        return self.knn_estimator_.predict(dist_mat)
    
    def predict_proba(self, X):
        """
        Predict class probabilities for samples in X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        array-like of shape (n_samples, n_classes)
            The predicted class probabilities.
        """
        distance = self.distance
        distance_params = self.distance_params
        dist_mat = pairwise_distance(X,self.fit_X,symmetric=False,distance=distance)

        dist_mat[dist_mat < 0] = 0
        dist_mat = np.nan_to_num(dist_mat,nan=10e30)

        return self.knn_estimator_.predict_proba(dist_mat)
    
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
        distance_params = self.distance_params

        dist_mat = pairwise_distance(X,X2,distance=distance)

        return dist_mat
