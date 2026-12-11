"""ResNet Classifier for Time Series Classification.

This class implements a Residual Network (ResNet) for time series classification tasks,
integrating with PyTorch Lightning for efficient model training and evaluation.

"""
from pytskit._not_included import require_model

from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier

from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.resnet import ResNet

# Import Lightning and PyTorch for model training and tensor operations.
import lightning as L
import torch


class ResNetClassifier(DeepLearningClassifier):
    """
    Residual Network (ResNet) Classifier for time series data.

    This classifier utilizes a ResNet architecture for time series classification tasks,
    leveraging PyTorch Lightning for efficient model training and evaluation.

    Parameters
    ----------
    loss_fn : callable, optional (default=None)
        The loss function to optimize. If `None`, a default loss function is used.
    input_shape : tuple, optional (default=None)
        Shape of the input data in the format (n_samples, n_channels, n_timepoints).
    n_classes : int, default=7
        Number of output classes for classification.
    n_feature_maps : int, default=64
        Number of feature maps in the ResNet layers.
    strides : list of int, optional (default=[1, 1, 1])
        Strides for the convolutional layers in the ResNet.
    kernel_sizes : list of int, optional (default=[8, 5, 7])
        Kernel sizes for the convolutional layers in the ResNet.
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
    model : ResNet
        The ResNet model instance.
    module : TimeSeriesClassificationModule
        A Lightning module encapsulating the model and loss function.


    """

    def __init__(self,
                 loss_fn=None,
                 input_shape=None,
                 n_classes=7,
                 n_feature_maps=64,
                 strides=[1, 1, 1],
                 kernel_sizes=[8, 5, 7],
                 epochs=1000
        ):
        require_model("ResNet (classification)")
        """
        Initializes the ResNetClassifier with the specified parameters.

        Parameters
        ----------
        loss_fn : callable, optional
            The loss function to optimize during training.
        input_shape : tuple
            The shape of the input data, in the format (n_samples, n_channels, n_timepoints).
        n_classes : int, default=7
            Number of output classes for classification.
        n_feature_maps : int, default=64
            Number of feature maps in the ResNet layers.
        strides : list of int
            Strides for the convolutional layers.
        kernel_sizes : list of int
            Kernel sizes for the convolutional layers.
        epochs : int, default=1000
            Number of epochs to train the model.
        """
        # Set the name of the classifier.
        self.name = 'ResNetClassifier'

        # Initialize the number of epochs.
        self.epochs = epochs
        
        # Initialize the Lightning Trainer with specified epochs.
        self.trainer = L.Trainer(max_epochs=self.epochs)

        # Unpack the input shape tuple.
        (n_samples, n_channels, n_timepoints) = input_shape

        # Initialize the ResNet model with the specified input and output dimensions.
        self.model = ResNet(
            in_channels=n_channels,
            out_channels=n_classes,
            n_feature_maps=n_feature_maps,
            strides=strides,
            kernel_sizes=kernel_sizes
        )

        # Assign the loss function.
        self.loss_fn = loss_fn

        # Wrap the model and loss function in a TimeSeriesClassificationModule for Lightning compatibility.
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)

    def fit(self, datamodule):
        """
        Train the ResNet classifier on the provided training data.

        Parameters
        ----------
        datamodule : TimeSeriesDataModule
            A Lightning DataModule object that handles the dataset for training.

        Returns
        -------
        self : ResNetClassifier
            Returns the instance itself to allow method chaining.
        """
        # Start the training process using the Lightning Trainer.
        self.trainer.fit(model=self.module, datamodule=datamodule)
        return self

    def predict(self, datamodule):
        """
        Generate predictions using the trained ResNet classifier on the given data.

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
        Evaluate the ResNet classifier on the test data.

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
