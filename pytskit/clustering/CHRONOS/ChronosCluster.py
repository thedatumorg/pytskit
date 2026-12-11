import os
import time
import torch
import numpy as np
from sklearn.cluster import KMeans
from pytskit.clustering.Cluster import Cluster
from pytskit.clustering.CHRONOS.chronos import BaseChronosPipeline as ChronosPipeline

class ChronosCluster(Cluster):
    """
    Clustering with Chronos time-series embeddings + K-Means.

    This class wraps a Chronos forecasting model to obtain time-series
    embeddings, then runs a standard K-Means clustering step on top of those
    embeddings.

    Workflow
    --------
    1. For each time series in `X`, call :meth:`ChronosPipeline.embed` to get
       a sequence of embeddings.
    2. Average over the time dimension to obtain a fixed-size representation.
    3. Run :class:`sklearn.cluster.KMeans` on the stacked representations.
    4. Return the resulting cluster labels.

    Parameters
    ----------
    n_clusters : int, optional (default=8)
        Number of clusters for K-Means.
    model_name : str, optional (default='amazon/chronos-t5-small')
        Name or path of the Chronos model checkpoint to load.
    device : str or dict, optional (default='cuda')
        Device or `device_map` passed to :meth:`ChronosPipeline.from_pretrained`
        (e.g. 'cuda', 'cpu', or a HuggingFace-style device_map).
    torch_dtype : str, optional (default='torch.bfloat16')
        String specifying the torch dtype to use for the Chronos model.
        Supported values:
        - 'torch.bfloat16'
        - 'torch.float16'
        - 'torch.float32'
    kmeans_init : str or array-like, optional (default='random')
        Initialization method for K-Means centroids. Passed directly to
        :class:`sklearn.cluster.KMeans`.
    kmeans_n_init : int, optional (default=1)
        Number of times K-Means will be run with different centroid seeds.
    kmeans_max_iter : int, optional (default=100)
        Maximum number of iterations for a single K-Means run.
    kmeans_tol : float, optional (default=1e-4)
        Tolerance for K-Means convergence.

    """
    def __init__(
            self, 
            n_clusters=8, 
            model_name='amazon/chronos-t5-small', 
            device='cuda', 
            torch_dtype='torch.bfloat16', 
            kmeans_init='random', 
            kmeans_n_init=1, 
            kmeans_max_iter=100, 
            kmeans_tol=1e-4
        ):
        self.n_clusters = n_clusters
        self.model_name = model_name
        self.device = device
        self.torch_dtype = torch_dtype
        self.kmeans_init = kmeans_init
        self.kmeans_n_init = kmeans_n_init
        self.kmeans_max_iter = kmeans_max_iter
        self.kmeans_tol = kmeans_tol

    def fit(self, X):
        """
        Fit the ChronosCluster model on the given time series.

        Currently, this method is a lightweight placeholder and **does not**
        store any learned centroids. The actual K-Means clustering is carried
        out inside :meth:`predict`.

        Parameters
        ----------
        X : iterable of torch.Tensor or torch.Tensor
            Input time series collection. Typical shape:

            - ``torch.Tensor`` of shape ``(n_series, context_length)``, or
            - iterable where each element is a tensor of shape
              ``(context_length,)`` or ``(context_length, features)`` depending
              on your Chronos setup.

        Returns
        -------
        self : ChronosCluster
            The fitted (no-op) instance, returned for API consistency.
        """
        print(f"shape of input: {np.array(X).shape}")
    def predict(self, X):
        """
        Compute Chronos embeddings and run K-Means clustering.

        Parameters
        ----------
        X : iterable of torch.Tensor or torch.Tensor
            Input time series collection. Each element `t` in `X` is passed to
            :meth:`ChronosPipeline.embed` as the `context`. For example:

            - ``torch.Tensor`` of shape ``(n_series, context_length)`` and
              iterating row-wise, or
            - iterable of tensors with shape ``(context_length,)``.

            The data should already be on the appropriate device or convertible
            (e.g., CPU tensors are moved inside Chronos as needed).

        Returns
        -------
        np.ndarray of shape (n_series,)
            Cluster labels assigned to each series.
        """
   
        start_time = time.time()

        # Default parameters
        model_name = self.model_name
        device_map = self.device
        torch_dtype_str = self.torch_dtype
        
        # Convert string to actual torch dtype
        if torch_dtype_str == 'torch.bfloat16':
            torch_dtype = torch.bfloat16
        elif torch_dtype_str == 'torch.float16':
            torch_dtype = torch.float16
        elif torch_dtype_str == 'torch.float32':
            torch_dtype = torch.float32
        else:
            torch_dtype = torch.bfloat16
        
        # KMeans parameters
        kmeans_init = self.kmeans_init
        kmeans_n_init = self.kmeans_n_init
        kmeans_max_iter = self.kmeans_max_iter
        kmeans_tol = self.kmeans_tol
        
        # Initialize pipeline
        pipeline = ChronosPipeline.from_pretrained(
            model_name,
            device_map=device_map,
            torch_dtype=torch_dtype,
        )
        
        # Extract embeddings
        rep = []
        for t in X:
            context = torch.as_tensor(t).detach().clone()
            if context.ndim == 2 and context.shape[-1] == 1:
                context = context.squeeze(-1)
            embeddings, tokenizer_state = pipeline.embed(context)
            representation = torch.mean(embeddings, dim=1).to(torch.float32)
            rep.append(representation.squeeze(dim=0).cpu().detach().numpy())
            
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
        print(f"Clustering completed in {elapsed:.2f} seconds.")
        return labels
