import time
import torch
import numpy as np
from sklearn.cluster import KMeans
from pytskit.clustering.Cluster import Cluster

try:
    from pytskit.clustering.MOMENT.momentfm.moment import MOMENTPipeline
except ImportError:
    MOMENTPipeline = None


class MomentCluster(Cluster):
    """
    Clustering with MOMENT representations + K-Means.

    This class wraps the MOMENT foundation model to produce fixed-length
    embeddings for univariate time series, and then performs K-Means
    clustering on those embeddings.

    Parameters
    ----------
    n_clusters : int, optional (default=8)
        Number of clusters to form with K-Means.

    model_name : str, optional (default='AutonLab/MOMENT-1-large')
        HuggingFace model identifier for MOMENT.

    kmeans_init : str or array-like, optional (default='random')
        Initialization method for the K-Means centroids.

    kmeans_n_init : int, optional (default=1)
        Number of initializations for K-Means.

    kmeans_max_iter : int, optional (default=100)
        Maximum number of K-Means iterations.

    kmeans_tol : float, optional (default=1e-4)
        Convergence tolerance for K-Means.
    """

    def __init__(
            self, 
            n_clusters=8, 
            model_name='AutonLab/MOMENT-1-large', 
            kmeans_init='random', 
            kmeans_n_init=1, 
            kmeans_max_iter=100, 
            kmeans_tol=1e-4
        ):
        self.n_clusters = n_clusters
        self.model_name = model_name
        self.kmeans_init = kmeans_init
        self.kmeans_n_init = kmeans_n_init
        self.kmeans_max_iter = kmeans_max_iter
        self.kmeans_tol = kmeans_tol

    def fit(self, X):
        """
        Placeholder `fit` method for API compatibility.

        Parameters
        ----------
        X : array-like
            Input time series. Only the shape is printed; no training occurs.
        """
        print(f"shape of input: {np.array(X).shape}")
    
    def predict(self, X):
        """
        Compute MOMENT embeddings and perform K-Means clustering.

        Parameters
        ----------
        X : array-like
            Time series input with shape:
            - (n_samples, L), or
            - iterable of arrays of shape (L,)

        Returns
        -------
        np.ndarray of shape (n_samples,)
            Cluster label for each time series.
        """
      
        start_time = time.time()
        model_name = self.model_name
        task_name = 'embedding'        
        # KMeans parameters
        kmeans_init = self.kmeans_init
        kmeans_n_init = self.kmeans_n_init
        kmeans_max_iter = self.kmeans_max_iter
        kmeans_tol = self.kmeans_tol
    
        # Initialize model
        model = MOMENTPipeline.from_pretrained(
            model_name, 
            model_kwargs={"task_name": task_name},
        )
        model.init()
        
        # Check if CUDA is available
        if torch.cuda.is_available():
            model.cuda()
            device = 'cuda'
        else:
            device = 'cpu'
        
        # Extract embeddings
        rep = []
        for t in X:
            context = torch.tensor(t).unsqueeze(0).unsqueeze(0).to(torch.float32)
            if device == 'cuda':
                context = context.cuda()
            
            # Use the forward method with x_enc parameter
            embeddings = model.forward(x_enc=context)
            representation = embeddings.embeddings.squeeze(0).detach().cpu().numpy()
            rep.append(representation)
            
        rep = np.array(rep)
        
        # Perform clustering
        kmeans = KMeans(
            n_clusters=self.n_clusters, 
            init=kmeans_init, 
            n_init=kmeans_n_init,
            max_iter=kmeans_max_iter,
            tol=kmeans_tol,
            random_state=42
        )
        labels = kmeans.fit_predict(rep)
        
        elapsed = time.time() - start_time
        print(f"MOMENT clustering completed in {elapsed:.2f} seconds.")
        return labels
