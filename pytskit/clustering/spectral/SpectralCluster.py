from pytskit.clustering.Cluster import Cluster
from sklearn.cluster import SpectralClustering
import numpy as np

class SpectralCluster(Cluster):
    """
    Spectral clustering wrapper for pytskit.

    This class provides a wrapper around ``sklearn.cluster.SpectralClustering`` so 
    that it integrates cleanly with the pytskit clustering API. Spectral clustering 
    uses the eigenvectors of a similarity (affinity) matrix to perform clustering 
    in a low-dimensional embedded space.

    Unlike centroid-based algorithms (e.g., KMeans), spectral clustering is 
    particularly effective when clusters are **non-convex**, **manifold-shaped**, 
    or lie on a **graph structure**.

    Parameters
    ----------
    n_clusters : int, optional (default=8)
        Number of clusters to form.
    affinity : {"rbf", "nearest_neighbors"}, optional (default="rbf")
        How to construct the affinity matrix:

        - ``"rbf"`` — uses the RBF (Gaussian) kernel  
        - ``"nearest_neighbors"`` — builds a kNN graph  
        - Custom kernels are also allowed if a callable is passed.
    gamma : float, optional (default=1.0)
        RBF kernel coefficient used when ``affinity="rbf"``.
        Larger gamma → sharper similarity decay.
    assign_labels : {"kmeans", "discretize"}, optional (default="kmeans")
        Method used to cluster the eigenvectors:

        - ``"kmeans"`` — standard KMeans post-processing  
        - ``"discretize"`` — direct eigenvector discretization  
    random_state : int or None, optional
        Controls reproducibility of eigenvector initialization and KMeans.
    n_jobs : int or None, optional
        Number of parallel jobs (only affects nearest-neighbor graph construction).

    Attributes
    ----------
    model : sklearn.cluster.SpectralClustering
        The wrapped spectral clustering estimator after fitting.
    labels_ : np.ndarray or None
        Cluster labels assigned during ``fit``. Noise is not used in Spectral Clustering
        (no -1 labels like DBSCAN/OPTICS).
    """

    def __init__(self, 
                 n_clusters=8,
                 affinity='rbf',  # Affinity matrix: 'nearest_neighbors' or 'rbf'
                 gamma=1.0,       # Kernel coefficient for 'rbf' affinity
                 assign_labels='kmeans',
                 random_state=None,
                 n_jobs=None):

        self.model = SpectralClustering(
            n_clusters=n_clusters,
            affinity=affinity,
            gamma=gamma,
            assign_labels=assign_labels,
            random_state=random_state,
            n_jobs=n_jobs
        )

    def fit(self, X):
        """
        Fit the Spectral Clustering model to the data.

        Parameters
        ----------
        X : numpy.ndarray
            The input data array of shape (n_samples, n_features).
        """
        self.model.fit(X)
        return self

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
        return self.model.fit_predict(X)
