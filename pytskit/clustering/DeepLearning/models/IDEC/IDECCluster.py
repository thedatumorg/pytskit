import torch
import torch.nn as nn
import torch.optim as optim
from pytskit.clustering.DeepLearningCluster import DeepLearningCluster
import torch.nn.functional as F
from sklearn.cluster import KMeans
import numpy as np
from .DECCluster import ClusteringLayer, DECCluster


class IDECCluster(DECCluster):
    """
    IDEC (Improved Deep Embedded Clustering) PyTorch Implementation
    
    Parameters
    ----------
    hidden_dims: 
        List of hidden dimensions for the autoencoder, if None will be set automatically
    n_clusters: 
        Number of clusters, if None will be inferred from y during fit
    alpha: 
        Degrees of freedom parameter in Student's t-distribution
    gamma: 
        Weight of KL divergence loss, reconstruction loss weight is fixed to 1
    **kwargs: 
        Other parameters passed to the base class
    """
    def __init__(self, hidden_dims=None, n_clusters=None, alpha=1.0, gamma=0.1, **kwargs):
        
        # Check if n_clusters is in kwargs
        if 'n_clusters' in kwargs:
            n_clusters = kwargs['n_clusters']
            
        # Initialize hidden_dims if not provided
        if hidden_dims is None:
            hidden_dims = [500, 500, 2000, 10]
            
        super(IDECCluster, self).__init__(
            hidden_dims=hidden_dims, 
            n_clusters=n_clusters, 
            alpha=alpha, 
            **kwargs
        )
        self.gamma = gamma  # Weight parameter for balancing clustering and reconstruction losses
        self.initialized = False
    
    def forward(self, x):
        """Forward pass, returns clustering probabilities and reconstruction"""
        if not self.initialized:
            self._init_network(x.shape)
        
        if self.clustering is None:
            raise ValueError("Clustering layer not initialized. Call fit() first.")
            
        z = self.encode(x)
        q = self.clustering(z)
        x_recon = self.decode(z)
        return q, x_recon
    
    def fit(self, X, y=None):
        """
        Fit the IDEC model to the data.
        Parameters
        ----------
        X : numpy.ndarray or torch.Tensor
            The input data array of shape (n_samples, n_features) or (n_samples, n_channels, seq_len).
        y : numpy.ndarray or torch.Tensor, optional
            True labels for the data, used to determine number of clusters if n_clusters is None.
        Returns
        -------
        best_loss : float
            The best loss achieved during training.
        """
        # Convert input to numpy array if it's not
        if isinstance(X, torch.Tensor):
            X = X.detach().cpu().numpy()
        X = np.asarray(X)
        
        # Handle 3D input
        if X.ndim == 3:
            n_samples, n_channels, seq_len = X.shape
            X = X.reshape(n_samples, -1)  # Flatten the time series
        
        # If n_clusters is None and y is provided, use number of unique labels as n_clusters
        if self.n_clusters is None and y is not None:
            self.n_clusters = len(np.unique(y))
            print(f"Automatically setting n_clusters to {self.n_clusters} based on unique labels")
        
        # Check if n_clusters is set
        if self.n_clusters is None:
            raise ValueError("n_clusters must be specified or labels must be provided")
            
        # Initialize clustering layer
        self._init_clustering_layer()
        
        if not self.pretrained:
            self.pretrain(X)
        
        print('Initializing cluster centers with k-means...')
        X = torch.FloatTensor(X)
        if torch.cuda.is_available():
            X = X.cuda()
            self.cuda()
            
        features = self.encode(X).detach().cpu().numpy()
        kmeans = KMeans(n_clusters=self.n_clusters, n_init=20)
        y_pred = kmeans.fit_predict(features)
        self.clustering.clusters.data = torch.FloatTensor(kmeans.cluster_centers_)
        if torch.cuda.is_available():
            self.clustering.clusters.data = self.clustering.clusters.data.cuda()
        
        train_loader = torch.utils.data.DataLoader(X, batch_size=self.batch_size, shuffle=True)
        optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)
        
        print('Training IDEC...')
        for epoch in range(self.epochs):
            total_loss = 0
            for batch_x in train_loader:
                if torch.cuda.is_available():
                    batch_x = batch_x.cuda()
                    
                optimizer.zero_grad()
                
                # Forward pass
                q, x_recon = self(batch_x)
                p = self.target_distribution(q.detach())
                
                # Calculate clustering loss (KL divergence) and reconstruction loss (MSE)
                kl_loss = F.kl_div(q.log(), p, reduction='batchmean')
                recon_loss = F.mse_loss(x_recon, batch_x)
                
                # Total loss = gamma * clustering loss + reconstruction loss
                loss = self.gamma * kl_loss + recon_loss
                
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if epoch % 10 == 0:
                print(f'Epoch {epoch}, Total loss: {total_loss/len(train_loader):.4f}')
                
            if total_loss < self.best_loss:
                self.best_loss = total_loss
                
        return self.best_loss

    def predict(self, X):
        """
        Predict cluster labels
        Parameters
        ----------
        X : numpy.ndarray or torch.Tensor
            The input data array of shape (n_samples, n_features) or (n_samples, n_channels, seq_len).
        Returns
        -------
        numpy.ndarray
            Predicted cluster labels for each sample.
        """
        # Convert input to numpy array if it's not
        if isinstance(X, torch.Tensor):
            X = X.detach().cpu().numpy()
        X = np.asarray(X)
        
        # Handle 3D input
        if X.ndim == 3:
            n_samples, n_channels, seq_len = X.shape
            X = X.reshape(n_samples, -1)  # Flatten the time series
            
        X = torch.FloatTensor(X)
        if torch.cuda.is_available():
            X = X.cuda()
            
        q, _ = self(X)
        return q.argmax(1).cpu().detach().numpy()
