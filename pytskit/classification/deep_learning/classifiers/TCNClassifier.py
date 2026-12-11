"""Temporal Convolutional Network (TCN) Classifier for Time Series Classification.

This class implements a Temporal Convolutional Network (TCN) for time series classification tasks,
integrating with PyTorch Lightning for efficient model training and evaluation.

"""

from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.tcn import TCNClassifierModel

# Import Lightning and PyTorch for model training and tensor operations.
import lightning as L
import torch


class TCNClassifier(DeepLearningClassifier):
    """
    Temporal Convolutional Network (TCN) Classifier for time series data.

    This classifier leverages a TCN architecture for time series classification tasks,
    utilizing PyTorch Lightning for efficient model training and evaluation.

    Parameters
    ----------
    loss_fn : callable, optional (default=None)
        The loss function to optimize. If `None`, a default loss function is used.
    input_shape : tuple, optional (default=None)
        Shape of the input data in the format (n_samples, n_channels, n_timepoints).
    kernel_size : int, optional (default=2)
        The size of the convolutional kernel used in the TCN layers.
    dropout : float, optional (default=0.2)
        Dropout probability for the TCN layers.
    epochs : int, default=1000
        Number of epochs to train the model.

    Attributes
    ----------
    name : str
        Name of the classifier.
    epochs : int
        Number of training epochs.
    trainer : lightning.Trainer
        Lightning Trainer instance for managing the training loop.
    loss_fn : callable
        The loss function used for training.
    model : TemporalConvNet
        The TCN model instance.
    module : TimeSeriesClassificationModule
        A Lightning module encapsulating the model and loss function.


    """

    def __init__(self,
                 loss_fn=None,
                 input_shape=None,
                 n_classes=3,
                 kernel_size=2,
                 dropout=0.0,
                 epochs=1000
        ):
        """
        Initializes the TCNClassifier with the specified parameters.

        Parameters
        ----------
        loss_fn : callable, optional
            The loss function to optimize during training.
        input_shape : tuple
            The shape of the input data, in the format (n_samples, n_channels, n_timepoints).
        kernel_size : int, optional
            Size of the convolutional kernel used in the TCN layers.
        dropout : float, optional
            Dropout probability for the TCN layers.
        epochs : int, default=1000
            Number of epochs to train the model.
        """
        # Set the name of the classifier.
        self.name = 'TCNClassifier'

        # Initialize the number of epochs.
        self.epochs = epochs
        
        # Initialize the Lightning Trainer with specified epochs and automatic accelerator selection.
        self.trainer = L.Trainer(max_epochs=self.epochs, accelerator="auto")

        # Unpack the input shape tuple.
        (n_samples, n_channels, n_timepoints) = input_shape

        # Define the number of channels for the TCN layers; here we use the same number for each layer.
        num_channels = [64, 128, 128, 256, 512]
        
        # Initialize the TemporalConvNet model with the specified parameters.
        self.model = TCNClassifierModel(
            num_inputs=n_channels, 
            num_channels=num_channels, 
            kernel_size=kernel_size, 
            dropout=dropout,
            num_classes = n_classes
        )
        # Assign the loss function.
        self.loss_fn = loss_fn

        # Wrap the model and loss function in a TimeSeriesClassificationModule for Lightning compatibility.
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)

    def fit(self, datamodule):
        """
        Train the TCN classifier on the provided training data.

        Parameters
        ----------
        datamodule : TimeSeriesDataModule
            A Lightning DataModule object that handles the dataset for training.

        Returns
        -------
        self : TCNClassifier
            Returns the instance itself to allow method chaining.
        """
        # Start the training process using the Lightning Trainer.
        self.trainer.fit(model=self.module, datamodule=datamodule)
        return self

    def predict(self, datamodule):
        """
        Generate predictions using the trained TCN classifier on the given data.

        Parameters
        ----------
        datamodule : TimeSeriesDataModule
            A Lightning DataModule object that handles the dataset for prediction.

        Returns
        -------
        torch.Tensor
            The predicted class indices for the input data.
        """
        # Perform prediction using the Lightning Trainer.
        pred = self.trainer.predict(self.module, datamodule)

        # Concatenate the list of prediction tensors into a single tensor.
        pred = torch.cat(pred)

        # For each sample, select the class with the highest predicted probability.
        _, pred = torch.topk(pred, k=1, dim=1)

        return pred.squeeze(1)  # Squeeze to remove unnecessary dimensions.

    def test(self, datamodule):
        """
        Evaluate the TCN classifier on the test data.

        Parameters
        ----------
        datamodule : TimeSeriesDataModule
            A Lightning DataModule object that handles the dataset for testing.

        Returns
        -------
        list of dict
            A list containing dictionaries of test metrics, such as loss and accuracy.
        """
        # Perform testing using the Lightning Trainer.
        return self.trainer.test(dataloaders=datamodule, model=self.module)
