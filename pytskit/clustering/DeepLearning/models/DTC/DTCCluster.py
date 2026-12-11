import torch
import torch.nn as nn
import torch.optim as optim
from pytskit.clustering.DeepLearningCluster import DeepLearningCluster
import torch.nn.functional as F
from sklearn.cluster import KMeans
import numpy as np
from scipy.optimize import linear_sum_assignment
import os

# Define the TSClusteringLayer directly here
class TSClusteringLayer(nn.Module):
    """
    Clustering layer converts input sample (feature) to soft label, i.e. a vector that represents the probability of the
    sample belonging to each cluster. The probability is calculated with student's t-distribution.
    
    Parameters
    ----------
    n_clusters : int
        Number of clusters.
    hidden_dim : int
        Dimension of the hidden representation.
    weights : torch.Tensor, optional
        Tensor with shape `(n_clusters, hidden_dim)` which represents the initial cluster centers.
    alpha : float, optional (default=1.0)
        Parameter in Student's t-distribution.
    dist_metric : str, optional (default='eucl')
        Distance metric between sequences used in similarity kernel ('eucl' or 'cor').
    """

    def __init__(self, n_clusters, hidden_dim, weights=None, alpha=1.0, dist_metric='eucl'):
        super(TSClusteringLayer, self).__init__()
        self.n_clusters = n_clusters
        self.hidden_dim = hidden_dim
        self.alpha = alpha
        self.dist_metric = dist_metric
        
        # Initialize cluster centers
        if weights is not None:
            assert weights.shape == (n_clusters, hidden_dim), \
                f"Weights shape {weights.shape} doesn't match expected shape (n_clusters, hidden_dim)"
            self.clusters = nn.Parameter(weights)
        else:
            self.clusters = nn.Parameter(torch.Tensor(n_clusters, hidden_dim))
            nn.init.xavier_uniform_(self.clusters)
    
    def forward(self, x):
        """
        Forward pass of clustering layer.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape (batch_size, hidden_dim) or (batch_size, 1, hidden_dim)
            
        Returns
        -------
        torch.Tensor
            Soft cluster assignment probabilities with shape (batch_size, n_clusters)
        """
        # Ensure input is 2D (batch_size, hidden_dim)
        if x.dim() > 2:
            # If 3D tensor (batch_size, 1, hidden_dim), compress to 2D
            x = x.squeeze(1)
        elif x.dim() < 2:
            raise ValueError(f"Input tensor must have at least 2 dimensions, got {x.dim()}")
        
        # Compute distances
        if self.dist_metric == 'eucl':
            # Euclidean distance
            # Calculate squared differences: (batch_size, n_clusters, hidden_dim)
            diff = x.unsqueeze(1) - self.clusters.unsqueeze(0)
            # Square and sum over hidden_dim: (batch_size, n_clusters)
            norm_squared = torch.sum(diff * diff, dim=2)
        elif self.dist_metric == 'cor':
            # Correlation-based distance
            # Normalize tensors
            x_norm = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-8)
            c_norm = (self.clusters - self.clusters.mean(dim=1, keepdim=True)) / (self.clusters.std(dim=1, keepdim=True) + 1e-8)
            # Compute correlation coefficient
            corr = torch.matmul(x_norm, c_norm.t())
            # Convert to distance: 2*(1-corr) to make it between 0 and 2
            norm_squared = 2.0 * (1.0 - corr)
        else:
            raise ValueError(f"Unsupported distance metric: {self.dist_metric}. Use 'eucl' or 'cor'.")
        
        # Calculate student t-distribution
        q = 1.0 / (1.0 + (norm_squared / self.alpha))
        q = q ** ((self.alpha + 1.0) / 2.0)
        # Normalize probabilities
        q = q / q.sum(dim=1, keepdim=True)
        
        return q

# Define a cluster accuracy function
def cluster_acc(y_true, y_pred):
    """
    Calculate unsupervised clustering accuracy.
    
    Parameters
    ----------
    y_true : numpy.ndarray
        True labels
    y_pred : numpy.ndarray
        Predicted labels
        
    Returns
    -------
    float
        Clustering accuracy
    """
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    
    # Find optimal one-to-one mapping between cluster labels and true labels
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    
    # Calculate accuracy
    return sum([w[row_ind[i], col_ind[i]] for i in range(len(row_ind))]) / y_pred.size

class TemporalAutoencoder(nn.Module):
    def __init__(self, input_dim, timesteps, n_filters=50, kernel_size=10, pool_size=2, n_units=[50, 1]):
        super(TemporalAutoencoder, self).__init__()
        
        # Ensure kernel size does not exceed timesteps
        if kernel_size > timesteps:
            kernel_size = timesteps if timesteps % 2 == 1 else timesteps - 1
            print(f"Adjusting kernel size to: {kernel_size} (to match timesteps: {timesteps})")
        
        # Ensure pool size is appropriate
        if pool_size > timesteps:
            pool_size = 1
            print(f"Adjusting pool size to 1 (timesteps too small: {timesteps})")
        
        # Calculate padding size
        padding = (kernel_size - 1) // 2
        
        # Convolutional encoder part
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, n_filters, kernel_size, padding=padding),
            nn.LeakyReLU(),
            nn.MaxPool1d(pool_size)
        )
        
        # Calculate size after convolution and pooling
        self.conv_out_size = (timesteps + 2 * padding - kernel_size + 1) // pool_size
        # Ensure conv_out_size is at least 1
        self.conv_out_size = max(1, self.conv_out_size)
        
        # Encoder fully connected layers
        fc_layers = []
        input_size = n_filters * self.conv_out_size
        
        for i, n_unit in enumerate(n_units):
            fc_layers.append(nn.Linear(input_size, n_unit))
            if i < len(n_units) - 1:  # Add activation for all layers except the last
                fc_layers.append(nn.LeakyReLU())
            input_size = n_unit
            
        self.fc_encoder = nn.Sequential(*fc_layers)
        
        # Decoder layers
        decoder_layers = []
        for i in range(len(n_units) - 1, 0, -1):
            decoder_layers.append(nn.Linear(n_units[i], n_units[i-1]))
            decoder_layers.append(nn.LeakyReLU())
            
        decoder_layers.append(nn.Linear(n_units[0], n_filters * self.conv_out_size))
        decoder_layers.append(nn.LeakyReLU())
        
        self.fc_decoder = nn.Sequential(*decoder_layers)
        
        # Transposed convolution for upsampling
        self.deconv = nn.Sequential(
            nn.Upsample(scale_factor=pool_size),
            nn.Conv1d(n_filters, input_dim, kernel_size, padding=padding)
        )
        
        # Save parameters for reference
        self.kernel_size = kernel_size
        self.pool_size = pool_size
        self.padding = padding
        
    def forward(self, x):
        # Ensure input is 3D [batch_size, timesteps, features]
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # Add time dimension [batch_size, 1, features]
            
        # Convolutional encoding
        h = x.permute(0, 2, 1)  # Change to (batch_size, channels, seq_len)
        h = self.conv(h)
        
        # Flatten for fully connected layers
        h = h.reshape(h.size(0), -1)
        
        # Fully connected encoding
        z = self.fc_encoder(h)
        
        # Fully connected decoding
        h_decoded = self.fc_decoder(z)
        
        # Reshape for deconvolution
        h_decoded = h_decoded.reshape(h_decoded.size(0), -1, self.conv_out_size)
        
        # Deconvolution
        x_decoded = self.deconv(h_decoded)
        
        # Change back to original shape
        x_decoded = x_decoded.permute(0, 2, 1)
        
        return z, x_decoded

class DTCCluster(DeepLearningCluster):
    """
    Deep Temporal Clustering (DTC) model for time series data.
    
    This model combines a temporal autoencoder with a clustering layer to perform 
    joint representation learning and clustering of time series data.
    
    Parameters
    ----------
    n_clusters : int, optional
        Number of clusters, if None or -1, will be determined from data labels
    input_dim : int, optional
        Dimension of input features, if None, will be determined from input shape
    timesteps : int, optional
        Number of timesteps in input, if None, will be determined from input shape
    n_filters : int, optional (default=50)
        Number of filters in convolutional layer
    kernel_size : int, optional (default=10)
        Size of kernel in convolutional layer
    pool_size : int, optional (default=2)
        Size of pooling window
    n_units : list, optional (default=[50, 1])
        Number of units in each fully connected layer of encoder
    alpha : float, optional (default=1.0)
        Parameter in Student's t-distribution
    dist_metric : str, optional (default='eucl')
        Distance metric to use: 'eucl' for Euclidean, 'cor' for correlation
    """
    
    def __init__(self, n_clusters=None, input_dim=None, timesteps=None, n_filters=50, 
                 kernel_size=10, pool_size=2, n_units=[50, 1], alpha=1.0, 
                 dist_metric='eucl', batch_size=64, learning_rate=0.001, 
                 epochs=100, optimizer='adam', **kwargs):
        
        # Initialize DeepLearningCluster and nn.Module parent classes
        DeepLearningCluster.__init__(
            self, 
            batch_size=batch_size, 
            learning_rate=learning_rate, 
            epochs=epochs, 
            optimizer=optimizer, 
            **kwargs
        )
        nn.Module.__init__(self)
        
        # Model parameters
        self.n_clusters = n_clusters
        self.input_dim = input_dim
        self.timesteps = timesteps
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.pool_size = pool_size
        self.n_units = n_units
        self.alpha = alpha
        self.dist_metric = dist_metric
        
        # Initialize network components to None
        self.autoencoder = None
        self.clustering_layer = None
        self.model = None
        
        # Results
        self.cluster_centers_ = None
        self.labels_ = None
    
    def _init_network(self, input_shape):
        """
        Initialize the network based on input shape.
        
        Parameters
        ----------
        input_shape : tuple
            Shape of input data (n_samples, timesteps, features) or (n_samples, features)
        """
        # Handle different input dimensions
        if len(input_shape) == 3:
            _, timesteps, features = input_shape
        elif len(input_shape) == 2:
            samples, features = input_shape
            timesteps = 1  # Default timestep is 1
        else:
            raise ValueError(f"Unexpected input shape: {input_shape}. Expected 2D or 3D tensor.")
        
        # Update input_dim and timesteps if not provided
        if self.input_dim is None:
            self.input_dim = features
        if self.timesteps is None:
            self.timesteps = timesteps
            
        # Check if kernel_size needs adjustment
        kernel_size = self.kernel_size
        if kernel_size > self.timesteps:
            kernel_size = self.timesteps if self.timesteps % 2 == 1 else self.timesteps - 1
            if kernel_size < 1:
                kernel_size = 1
            print(f"Automatically adjusting kernel_size to {kernel_size} to match timesteps {self.timesteps}")
            self.kernel_size = kernel_size
            
        # Check if pool_size needs adjustment
        if self.pool_size > self.timesteps:
            self.pool_size = 1
            print(f"Automatically adjusting pool_size to 1 to match timesteps {self.timesteps}")
            
        # Initialize autoencoder
        self.autoencoder = TemporalAutoencoder(
            input_dim=self.input_dim,
            timesteps=self.timesteps,
            n_filters=self.n_filters,
            kernel_size=self.kernel_size,
            pool_size=self.pool_size,
            n_units=self.n_units
        )
        
        # Determine latent dimension (hidden representation size)
        self.hidden_dim = self.n_units[-1]
        
        # If n_clusters is not provided, it will be determined from labels later
        if self.n_clusters is None or self.n_clusters == -1:
            print("n_clusters not specified. Will be determined from data if labels are provided.")
            self.clustering_layer = None
        else:
            self._init_clustering_layer()
    
    def _init_clustering_layer(self):
        """Initialize the clustering layer."""
        self.clustering_layer = TSClusteringLayer(
            n_clusters=self.n_clusters,
            hidden_dim=self.hidden_dim,
            alpha=self.alpha,
            dist_metric=self.dist_metric
        )
    
    def encode(self, x):
        """
        Encode the input data.
        
        Parameters
        ----------
        x : torch.Tensor
            Input data tensor of shape (batch_size, timesteps, features)
            
        Returns
        -------
        z : torch.Tensor
            Encoded data tensor of shape (batch_size, hidden_dim)
        """
        # Ensure input dimension is correct
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        
        # Set model to eval mode
        self.autoencoder.eval()
        
        with torch.no_grad():
            z, _ = self.autoencoder(x)
        
        return z
    
    def decode(self, z):
        """Decode the latent representation."""
        raise NotImplementedError("Decoder is part of the forward pass.")
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Parameters
        ----------
        x : torch.Tensor
            Input data tensor of shape (batch_size, timesteps, features) or (batch_size, features)
            
        Returns
        -------
        z : torch.Tensor
            Encoded representation
        x_reconstructed : torch.Tensor
            Reconstructed input
        q : torch.Tensor or None
            Cluster assignment probabilities (if clustering_layer is initialized)
            Returns None if clustering_layer is not initialized
        """
        # Ensure input is 3D
        if x.dim() == 2:
            x = x.unsqueeze(1)  # Add time dimension
        
        # Ensure there are no NaN values
        if torch.isnan(x).any():
            print("Warning: Input data contains NaN values, will replace with 0")
            x = torch.where(torch.isnan(x), torch.zeros_like(x), x)
        
        # Validate if input size matches model configuration
        if x.size(1) < self.kernel_size and self.kernel_size > 1:
            print(f"Warning: Input timesteps ({x.size(1)}) is less than kernel size ({self.kernel_size}), may cause issues")

        try:
            z, x_reconstructed = self.autoencoder(x)
            
            if self.clustering_layer is not None:
                q = self.clustering_layer(z)
                return z, x_reconstructed, q
            else:
                # Return None for q to maintain consistent return interface
                return z, x_reconstructed, None
        except RuntimeError as e:
            print(f"Forward pass error: {str(e)}")
            print(f"Input shape: {x.shape}, kernel size: {self.kernel_size}, pool size: {self.pool_size}")
            raise
    
    @staticmethod
    def target_distribution(q):
        """
        Compute the target distribution p.
        
        Parameters
        ----------
        q : torch.Tensor
            Cluster assignment probabilities
            
        Returns
        -------
        p : torch.Tensor
            Target distribution
        """
        weight = q ** 2 / q.sum(0)
        return (weight.t() / weight.sum(1)).t()
    
    def pretrain(self, X, epochs=200):
        """
        Pretrain the autoencoder using the reconstruction loss.
        
        Parameters
        ----------
        X : numpy.ndarray or torch.Tensor
            Training data
        epochs : int, optional (default=200)
            Number of pretraining epochs
        """
        # Ensure X is a numpy array
        if isinstance(X, torch.Tensor):
            X = X.cpu().numpy()
            
        # Process 2D tensor
        if len(X.shape) == 2:
            X = X.reshape(X.shape[0], 1, X.shape[1])
            
        if self.autoencoder is None:
            self._init_network(X.shape)
        
        # Convert data to torch tensor
        X_tensor = torch.from_numpy(X).float()
        
        # Define reconstruction loss
        criterion = nn.MSELoss()
        
        # Initialize optimizer
        optimizer = torch.optim.Adam(self.autoencoder.parameters(), lr=self.learning_rate)
        
        # Training loop
        self.autoencoder.train()
        for epoch in range(epochs):
            # Forward pass
            _, X_reconstructed = self.autoencoder(X_tensor)
            
            # Compute loss
            loss = criterion(X_reconstructed, X_tensor)
            
            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Print progress
            if (epoch + 1) % 20 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
    
    def init_cluster_weights(self, X, y=None):
        """
        Initialize cluster centers using K-means on the encoded data.
        
        Parameters
        ----------
        X : numpy.ndarray or torch.Tensor
            Training data
        y : numpy.ndarray, optional
            Training labels, used to determine n_clusters if not specified
        """
        # Ensure X is in the correct format
        if isinstance(X, torch.Tensor):
            X = X.cpu().numpy()
            
        # Process 2D tensor
        if len(X.shape) == 2:
            X = X.reshape(X.shape[0], 1, X.shape[1])
            
        # If n_clusters was not specified or is -1, determine from labels
        if (self.n_clusters is None or self.n_clusters == -1) and y is not None:
            self.n_clusters = len(np.unique(y))
            print(f"Setting n_clusters to {self.n_clusters} based on number of unique labels")
        elif self.n_clusters is None or self.n_clusters == -1:
            self.n_clusters = 10  # Default value if neither n_clusters nor y is provided
            print(f"Using default n_clusters value: {self.n_clusters}")
        
        # Initialize clustering layer if not already done
        if self.clustering_layer is None:
            self._init_clustering_layer()
        
        # Convert data to torch tensor
        X_tensor = torch.from_numpy(X).float()
        
        # Get encoded representations
        self.autoencoder.eval()
        with torch.no_grad():
            z, _ = self.autoencoder(X_tensor)
        
        # Run k-means on encoded data
        kmeans = KMeans(n_clusters=self.n_clusters, n_init=20, random_state=0)
        kmeans.fit(z.numpy())
        
        # Initialize cluster centers
        self.clustering_layer.clusters.data = torch.from_numpy(kmeans.cluster_centers_).float()
        
        # Set cluster centers attribute
        self.cluster_centers_ = self.clustering_layer.clusters.data.numpy()
    
    def fit(self, X, y=None):
        """
        Fit the DTC model to the data.
        
        Parameters
        ----------
        X : numpy.ndarray or torch.Tensor
            Training data of shape (n_samples, timesteps, features) or (n_samples, features)
        y : numpy.ndarray, optional
            Training labels, used to determine n_clusters if not specified
            
        Returns
        -------
        self : object
            Trained model
        """
        # Ensure X is a numpy array
        if isinstance(X, torch.Tensor):
            X = X.cpu().numpy()
            
        # Process 2D tensor - if X is 2D, expand to 3D (samples, 1, features)
        if len(X.shape) == 2:
            X = X.reshape(X.shape[0], 1, X.shape[1])
            
        # Initialize network if not already done
        if self.autoencoder is None:
            self._init_network(X.shape)
        
        # Pretrain autoencoder
        print("Pretraining autoencoder...")
        self.pretrain(X)
        
        # Initialize cluster centers
        print("Initializing cluster centers with K-means...")
        self.init_cluster_weights(X, y)
        
        # Convert data to torch tensor
        X_tensor = torch.from_numpy(X).float()
        
        # Define losses
        recon_criterion = nn.MSELoss()
        
        # Initialize optimizer
        optimizer = torch.optim.Adam(
            list(self.autoencoder.parameters()) + list(self.clustering_layer.parameters()),
            lr=self.learning_rate
        )
        
        # Training loop
        print("Training DTC model...")
        self.autoencoder.train()
        self.clustering_layer.train()
        
        for epoch in range(self.epochs):
            # Forward pass - use forward method instead of calling self directly
            z, X_reconstructed, q = self.forward(X_tensor)
            
            # Update target distribution
            p = self.target_distribution(q.detach())
            
            # Compute losses
            recon_loss = recon_criterion(X_reconstructed, X_tensor)
            cluster_loss = -torch.sum(p * torch.log(q)) / X_tensor.size(0)  # KL divergence
            loss = recon_loss + cluster_loss
            
            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Update cluster assignments
            if (epoch + 1) % 10 == 0:
                # Get cluster assignments
                _, _, q = self.forward(X_tensor)
                y_pred = torch.argmax(q, dim=1).numpy()
                
                # Update labels
                self.labels_ = y_pred
                
                # Print progress
                if y is not None:
                    acc = cluster_acc(y, y_pred)
                    print(f"Epoch [{epoch+1}/{self.epochs}], Loss: {loss.item():.4f}, Clustering Accuracy: {acc:.4f}")
                else:
                    print(f"Epoch [{epoch+1}/{self.epochs}], Loss: {loss.item():.4f}")
        
        # Final cluster assignments
        _, _, q = self.forward(X_tensor)
        self.labels_ = torch.argmax(q, dim=1).numpy()
        
        # Set cluster centers
        self.cluster_centers_ = self.clustering_layer.clusters.data.numpy()
        
        return self
    
    def predict(self, X):
        """
        Predict the cluster assignments for the input data.
        
        Parameters
        ----------
        X : numpy.ndarray or torch.Tensor
            Data to predict
            
        Returns
        -------
        y_pred : numpy.ndarray
            Predicted cluster assignments
        """
        # Ensure X is in the correct format and dimensions
        if isinstance(X, torch.Tensor):
            X = X.cpu().numpy()
            
        # Process 2D tensor
        if len(X.shape) == 2:
            X = X.reshape(X.shape[0], 1, X.shape[1])
            
        # Convert data to torch tensor
        X_tensor = torch.from_numpy(X).float()
        
        # Set model to eval mode
        self.autoencoder.eval()
        self.clustering_layer.eval()
        
        # Forward pass to get cluster assignments
        with torch.no_grad():
            _, _, q = self.forward(X_tensor)
            y_pred = torch.argmax(q, dim=1).numpy()
        
        return y_pred

    def save(self, path, name=None, X=None):
        """
        Save model to disk
        
        Parameters
        ----------
        path : str
            Path to save directory
        name : str, optional
            Name to append to save file
        X : torch.Tensor, optional
            Sample data for reference
        """
        # Create save directory if it doesn't exist
        if not os.path.exists(path):
            os.makedirs(path)
            
        # Create save name
        if name is None:
            name = "dtc_model"
        save_path = os.path.join(path, f"{name}.pt")
        
        # Save model state dictionary
        model_state = {
            'model_state_dict': self.state_dict() if hasattr(self, 'state_dict') else None,
            'autoencoder_state_dict': self.autoencoder.state_dict() if self.autoencoder else None,
            'clustering_layer_state_dict': self.clustering_layer.state_dict() if self.clustering_layer else None,
            'optimizer_state_dict': self.optimizer.state_dict() if hasattr(self, 'optimizer') else None,
            'n_clusters': self.n_clusters,
            'input_dim': self.input_dim,
            'timesteps': self.timesteps,
            'n_filters': self.n_filters,
            'kernel_size': self.kernel_size,
            'pool_size': self.pool_size,
            'n_units': self.n_units,
            'alpha': self.alpha,
            'dist_metric': self.dist_metric,
            'labels_': self.labels_ if hasattr(self, 'labels_') else None,
            'cluster_centers_': self.cluster_centers_ if hasattr(self, 'cluster_centers_') else None
        }
        
        torch.save(model_state, save_path)
        print(f"Model saved to {save_path}")
