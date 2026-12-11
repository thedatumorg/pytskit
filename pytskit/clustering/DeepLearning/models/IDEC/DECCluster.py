import torch
import torch.nn as nn
import torch.optim as optim
from pytskit.clustering.DeepLearningCluster import DeepLearningCluster
import torch.nn.functional as F
from sklearn.cluster import KMeans
import numpy as np


class ClusteringLayer(nn.Module):
    def __init__(self, n_clusters, hidden_dim, alpha=1.0):
        super(ClusteringLayer, self).__init__()
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.clusters = nn.Parameter(torch.Tensor(n_clusters, hidden_dim))
        torch.nn.init.xavier_uniform_(self.clusters)

    def forward(self, x):
        """
        Student's t-distribution，用于计算样本到聚类中心的软分配概率
        公式: q_ij = (1 + ||x_i - μ_j||²/α)^(-(α+1)/2) / Σ_j (1 + ||x_i - μ_j||²/α)^(-(α+1)/2)
        
        参数:
            x: 样本向量，形状为 (batch_size, hidden_dim)
            
        返回:
            q: Student's t-distribution (软标签)，形状为 (batch_size, n_clusters)
        """
        # 计算每个样本与每个聚类中心之间的欧氏距离的平方
        norm_squared = torch.sum((x.unsqueeze(1) - self.clusters) ** 2, dim=2)
        # 计算Student's t-distribution的分子
        numerator = 1.0 / (1.0 + (norm_squared / self.alpha))
        numerator = numerator ** ((self.alpha + 1.0) / 2.0)
        # 归一化，保证每行（每个样本）的概率和为1
        q = numerator / numerator.sum(dim=1, keepdim=True)
        return q

class DECCluster(DeepLearningCluster):
    """
    Deep Embedded Clustering (DEC) for feature and cluster learning.

    This class implements a DEC-style clustering model that combines an
    autoencoder with a clustering layer. The pipeline is:

    1. **Pretrain** a deep autoencoder to learn a compact latent space.
    2. **Initialize** cluster centers in the latent space using K-Means.
    3. **Refine** the encoder and cluster assignments jointly by minimizing
       the KL divergence between the soft assignments and a sharpened
       target distribution.

    The implementation supports both:
    - 2D inputs: ``(n_samples, n_features)``
    - 3D inputs: ``(n_samples, n_channels, seq_len)`` which are flattened
      to ``n_features = n_channels * seq_len`` for the MLP encoder/decoder.

    Parameters
    ----------
    hidden_dims : list[int], optional (default=[500, 500, 2000, 10])
        MLP hidden layer sizes for the encoder/decoder. The last element
        is used as the latent dimension.
    n_clusters : int or None, optional (default=None)
        Number of clusters to learn. If not provided at construction time,
        it can be inferred from labels `y` passed to :meth:`fit`, based on
        the number of unique label values.
    alpha : float, optional (default=1.0)
        Degrees of freedom / shape parameter used in the Student's t-distribution
        in the clustering layer (controls softness of assignments).
    **kwargs :
        Additional keyword arguments passed to :class:`DeepLearningCluster`
        (e.g., ``batch_size``, ``learning_rate``, ``epochs``).

    Attributes
    ----------
    hidden_dims : list[int]
        Architecture configuration of the encoder/decoder network.
    n_clusters : int or None
        Number of clusters; determined either from the constructor or from
        labels in :meth:`fit`.
    alpha : float
        Shape parameter for the clustering distribution.
    pretrained : bool
        Whether the autoencoder pretraining phase has been completed.
    best_loss : float
        Best (lowest) clustering loss observed during training.
    initialized : bool
        Whether the encoder/decoder network has been constructed.
    clustering : ClusteringLayer or None
        The trainable clustering layer mapping latent features to soft
        cluster assignments (Q matrix).
    input_dim : int
        Flattened input dimensionality used by the MLP encoder/decoder.
    encoder : torch.nn.Module
        MLP encoder network mapping inputs to latent representations.
    decoder : torch.nn.Module
        MLP decoder network reconstructing inputs from latent codes.
    """

    def __init__(self, hidden_dims=None, n_clusters=None, alpha=1.0, **kwargs):
        super(DECCluster, self).__init__(**kwargs)

        # Check if n_clusters is in kwargs
        if 'n_clusters' in kwargs:
            n_clusters = kwargs['n_clusters']
            
        # Initialize hidden_dims if not provided
        if hidden_dims is None:
            hidden_dims = [500, 500, 2000, 10]
            
        self.hidden_dims = hidden_dims
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.pretrained = False
        self.best_loss = float('inf')
        self.initialized = False
        self.clustering = None  # 初始化时不创建ClusteringLayer，因为n_clusters可能未知
        
    def _init_network(self, input_shape):
        """Initialize network based on input data shape"""
        if self.initialized:
            return
            
        # Get input dimension
        if len(input_shape) == 3:  # (batch_size, channels, sequence_length)
            self.input_dim = input_shape[1] * input_shape[2]
        else:
            self.input_dim = input_shape[1]
            
        # Build encoder layers
        self.encoder = nn.Sequential(
            nn.Flatten(),  # Flatten time series
            nn.Linear(self.input_dim, self.hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(self.hidden_dims[0], self.hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(self.hidden_dims[1], self.hidden_dims[-1])
        )
        
        # Build decoder layers
        self.decoder = nn.Sequential(
            nn.Linear(self.hidden_dims[-1], self.hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(self.hidden_dims[1], self.hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(self.hidden_dims[0], self.input_dim)
        )
        
        if len(input_shape) == 3:
            # Add reconstruction layer to restore original shape
            self.decoder = nn.Sequential(
                self.decoder,
                nn.Unflatten(1, (input_shape[1], input_shape[2]))
            )
        
        self.initialized = True
        
        # Move model to GPU if available
        if torch.cuda.is_available():
            self.cuda()

    def _init_clustering_layer(self):
        """Initialize clustering layer after n_clusters is determined"""
        if self.clustering is None and self.n_clusters is not None:
            # Clustering layer
            self.clustering = ClusteringLayer(self.n_clusters, self.hidden_dims[-1], self.alpha)
            
            # Move to GPU if available
            if torch.cuda.is_available():
                self.clustering = self.clustering.cuda()

    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        if not self.initialized:
            self._init_network(x.shape)
        
        if self.clustering is None:
            raise ValueError("Clustering layer not initialized. Call fit() first.")
            
        z = self.encode(x)
        q = self.clustering(z)
        return q
    
    @staticmethod
    def target_distribution(q):
        weight = q ** 2 / q.sum(0)
        return (weight.T / weight.sum(1)).T
    
    def pretrain(self, X, epochs=200):
        """Pretrain the autoencoder"""
        print('Pretraining autoencoder...')
        X = torch.FloatTensor(X)
        if not self.initialized:
            self._init_network(X.shape)
            
        if torch.cuda.is_available():
            X = X.cuda()
            
        train_loader = torch.utils.data.DataLoader(X, batch_size=self.batch_size, shuffle=True)
        optimizer = optim.Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), 
                             lr=self.learning_rate)
        
        for epoch in range(epochs):
            total_loss = 0
            for batch_x in train_loader:
                if torch.cuda.is_available():
                    batch_x = batch_x.cuda()
                optimizer.zero_grad()
                z = self.encode(batch_x)
                x_recon = self.decode(z)
                loss = F.mse_loss(x_recon, batch_x)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if epoch % 10 == 0:
                print(f'Epoch {epoch}, Loss: {total_loss/len(train_loader):.4f}')
        
        self.pretrained = True

    def fit(self, X, y=None):
        """
        Train the DEC model (autoencoder + clustering refinement).

        This procedure:
        1. Converts inputs to numpy / flattened form if necessary.
        2. If `n_clusters` is None and labels `y` are provided, infers
           `n_clusters` from the number of unique labels.
        3. Initializes the clustering layer and (if needed) pretrains
           the autoencoder.
        4. Initializes cluster centers in latent space using K-Means.
        5. Optimizes the KL divergence between current assignments `q`
           and target distribution `p`.

        Parameters
        ----------
        X : array-like or torch.Tensor
            Input data of shape:
            - (n_samples, n_features), or
            - (n_samples, n_channels, seq_len)
        y : array-like or None, optional (default=None)
            Optional labels for determining `n_clusters` when it is not
            specified. If provided and `n_clusters` is None, then
            `n_clusters = len(np.unique(y))`.

        Returns
        -------
        float
            The best (lowest) training loss observed during DEC refinement.

        Raises
        ------
        ValueError
            If `n_clusters` is still None after attempting to infer it
            from `y`.
        """

        # Convert input to numpy array if it's not
        if isinstance(X, torch.Tensor):
            X = X.detach().cpu().numpy()
        X = np.asarray(X)
        
        # Handle 3D input
        if X.ndim == 3:
            n_samples, n_channels, seq_len = X.shape
            X = X.reshape(n_samples, -1)  # Flatten the time series
        
        # 如果n_clusters为None且y不为None，则使用标签数量作为n_clusters
        if self.n_clusters is None and y is not None:
            self.n_clusters = len(np.unique(y))
            print(f"Automatically setting n_clusters to {self.n_clusters} based on unique labels")
        
        # 检查n_clusters是否已设置
        if self.n_clusters is None:
            raise ValueError("n_clusters must be specified or labels must be provided")
            
        # 初始化聚类层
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
        
        print('Training DEC...')
        for epoch in range(self.epochs):
            total_loss = 0
            for batch_x in train_loader:
                if torch.cuda.is_available():
                    batch_x = batch_x.cuda()
                optimizer.zero_grad()
                q = self(batch_x)
                p = self.target_distribution(q.detach())
                loss = F.kl_div(q.log(), p, reduction='batchmean')
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if epoch % 10 == 0:
                print(f'Epoch {epoch}, Loss: {total_loss/len(train_loader):.4f}')
                
            if total_loss < self.best_loss:
                self.best_loss = total_loss
                
        return self.best_loss

    def predict(self, X):
        """
        Predict hard cluster labels for new data.

        Parameters
        ----------
        X : array-like or torch.Tensor
            Input data of shape:
            - (n_samples, n_features), or
            - (n_samples, n_channels, seq_len)

        Returns
        -------
        np.ndarray of shape (n_samples,)
            Cluster indices obtained by argmax over soft assignments `q`.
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
            
        q = self(X)
        return q.argmax(1).cpu().detach().numpy()


