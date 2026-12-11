import torch
import torch.nn as nn

class DeepLearningCluster(nn.Module):
    """
    Base class for deep learning clustering models.
    """

    def __init__(self, batch_size=64, learning_rate=0.0001, epochs=100, optimizer='adam', **kwargs):
        super().__init__()
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.optimizer_name = optimizer
        self.optimizer = None  # This will be initialized in the subclass

    def initialize_optimizer(self, parameters):
        """
        Initialize the optimizer based on the optimizer name.
        """
        if self.optimizer_name == 'adam':
            self.optimizer = torch.optim.Adam(parameters, lr=self.learning_rate)
        elif self.optimizer_name == 'sgd':
            self.optimizer = torch.optim.SGD(parameters, lr=self.learning_rate)
        else:
            raise ValueError(f"Unsupported optimizer: {self.optimizer_name}")

    def fit(self, X):
        raise NotImplementedError("Subclasses should implement this method.")

    def predict(self, X):
        raise NotImplementedError("Subclasses should implement this method.") 