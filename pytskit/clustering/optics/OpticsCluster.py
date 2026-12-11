# sklearn implementation of OPTICS clustering algorithm 


from pytskit.clustering.Cluster import Cluster
from sklearn.cluster import OPTICS
import numpy as np

class OPTICSCluster(Cluster):
    """
    OPTICS clustering wrapper for pytskit.

    This class provides a thin wrapper around ``sklearn.cluster.OPTICS`` so that
    it integrates cleanly with the pytskit clustering API. OPTICS (Ordering Points
    To Identify the Clustering Structure) is a density-based clustering algorithm
    similar to DBSCAN but able to recover clusters of varying density by computing
    a reachability ordering.

    The input data is assumed to be a 2D array of shape:

        - ``(n_samples, n_features)``

    and no time-series specific structure is assumed — this is a general
    feature-space clustering algorithm.

    Parameters
    ----------
    n_clusters : int or None, optional (default=None)
        Optional number of clusters to extract. Only used when
        ``cluster_method='kdtree'`` or when explicitly supported by OPTICS.
        For most cases, clusters are determined automatically by the algorithm.
    min_samples : int, optional (default=5)
        The minimum number of samples in a neighborhood for a point to be
        considered a core point.
    max_eps : float, optional (default=np.inf)
        Maximum reachability distance to consider. Points beyond ``max_eps`` may
        be automatically labeled as noise.
    metric : str or callable, optional (default='minkowski')
        Distance metric passed to OPTICS.
    p : int, optional (default=2)
        Power parameter for Minkowski metric.
    metric_params : dict, optional
        Additional parameters to pass to the distance metric.
    cluster_method : {"xi", "dbscan"}, optional (default="xi")
        Whether to extract clusters using the Xi method or DBSCAN-style extraction.
    eps : float or None, optional
        Optional epsilon value used only when ``cluster_method='dbscan'``.
    xi : float, optional (default=0.05)
        Minimum steepness threshold used by the Xi clustering method.
    predecessor_correction : bool, optional (default=True)
        Whether to correct cluster predecessor relationships.
    min_cluster_size : int or float, optional
        Minimum number of samples needed to form a cluster.
    algorithm : {"auto", "ball_tree", "kd_tree", "brute"}, optional (default="auto")
        Search algorithm used internally by OPTICS.
    leaf_size : int, optional (default=30)
        Leaf size for tree-based nearest neighbor structures.
    memory : str or object, optional
        Used by sklearn for caching neighbor searches.
    n_jobs : int or None, optional (default=None)
        Number of parallel jobs for distance computations. ``None`` means 1.

    Attributes
    ----------
    model : sklearn.cluster.OPTICS
        The wrapped OPTICS instance after fitting.
    labels_ : np.ndarray or None
        Cluster labels assigned during ``fit``. Noise points have label ``-1``.
    ordering_ : np.ndarray or None
        Reachability ordering of samples (from sklearn's OPTICS).
    reachability_ : np.ndarray or None
        Reachability distances for each sample.
    """

    def __init__(self,
                 n_clusters=None, 
                 min_samples=5, 
                 max_eps=np.inf, 
                 metric='minkowski', 
                 p=2, 
                 metric_params=None, 
                 cluster_method='xi', 
                 eps=None, 
                 xi=0.05, 
                 predecessor_correction=True, 
                 min_cluster_size=None, 
                 algorithm='auto', 
                 leaf_size=30, 
                 memory=None, 
                 n_jobs=None   
                 ):
        self.model = OPTICS(min_samples=min_samples,
                            max_eps=max_eps,
                            metric=metric,
                            p=p,
                            metric_params=metric_params,
                            cluster_method=cluster_method,
                            eps=eps,
                            xi=xi,
                            predecessor_correction=predecessor_correction,
                            min_cluster_size=min_cluster_size,
                            algorithm=algorithm,
                            leaf_size=leaf_size,
                            memory=memory,
                            n_jobs=n_jobs
                            )

    def fit(self, X):
        """
        Fit the OPTICS model to the dataset.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input dataset.

        Returns
        -------
        OPTICSCluster
            The fitted clustering instance.

        Notes
        -----
        After fitting, the following OPTICS attributes become available:

        - ``labels_``  
        - ``reachability_``  
        - ``ordering_``  
        - ``core_distances_``  
        """
        self.model.fit(X)
        return self
        

    def predict(self, X):
        """
        Assign cluster labels to samples.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input dataset to cluster.

        Returns
        -------
        np.ndarray of shape (n_samples,)
            Cluster labels for each point. Noise is labeled as ``-1``.

        Notes
        -----
        Internally uses ``fit_predict`` from sklearn, which fits OPTICS on the
        input data and returns the resulting cluster labels. For standalone
        prediction without recomputing the model, sklearn OPTICS does not
        provide a direct `predict` API.
        """
        return self.model.fit_predict(X)
        