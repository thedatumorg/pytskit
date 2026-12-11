"""Multi-Scale Attention Convolutional Neural Network Classifier."""
from pytskit._not_included import require_model

# Import necessary modules from sklearn and pytskit packages.
from sklearn.utils import check_random_state

from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.macnn import MACNN
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule

# Import PyTorch and Lightning for model training and tensor operations.
import torch
import lightning as L


class MACNNClassifier(DeepLearningClassifier):
    """
    Multi-Scale Attention Convolutional Neural Network Classifier.

    This classifier leverages a Multi-Scale Attention Convolutional Neural Network (MACNN)
    architecture for time-series classification tasks. It integrates PyTorch and Lightning
    for efficient model training and evaluation.

    Parameters
    ----------
    loss_fn : callable, optional (default=None)
        The loss function to optimize. If `None`, a default loss function is used.
    input_shape : tuple, optional (default=None)
        Shape of the input data in the format (n_samples, n_channels, n_timepoints).
    lr: float, default=0.0001
        Learning rate for model training.
    n_classes : int, default=7
        Number of output classes for classification.
    filters : list of int, default=[64,128,256]
        Number of convolutional filters per scale.
    reduction_factor : int, default=16
        Reduction factor for the hidden dimension of Attention blocks.
    epochs : int, default=1500
        Number of epochs to train the model.
    callbacks : list of lightning.callbacks.Callback, optional (default=None)
        List of callbacks to apply during training.
    random_state : int, default=0
        Seed for random number generators to ensure reproducibility.
    verbose : bool, default=False
        If `True`, prints model summary and training information.
    
    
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
    model : MACNNModel
        The MACNN model instance.
    module : TimeSeriesClassificationModule
        A Lightning module encapsulating the model and loss function.

    References
    ----------
    .. [1] Wei Chen et al., "Multi-scale Attention Convolutional Neural Network for Time Series Classification,"
       Neural Networks, Volume 136, 2021, Pages 126-140, ISSN 0893-6080,
       https://doi.org/10.1016/j.neunet.2021.01.001.

    """

    def __init__(
        self,
        loss_fn=None,
        input_shape=None,
        lr=0.0001,
        n_classes=7,
        filters=[64,128,256],
        reduction_factor=16,
        epochs=1500,
        callbacks=None,
        random_state=0,
        verbose=False,
    ):
        require_model("MACNN")
        """
        Initializes the MACNNClassifier.
        """

        (_, n_channels, _) = input_shape
        # Ensure reproducibility by setting the random state.
        check_random_state(random_state)

        # Set the name of the classifier.
        self.name = 'MACNNClassifier'

        # Initialize the number of epochs.
        self.epochs = epochs

        # Initialize the Lightning Trainer with specified epochs and other configurations.
        self.trainer = L.Trainer(
            max_epochs=self.epochs,
            accelerator="auto",  # Automatically selects GPU if available.
            devices=1,
            strategy="auto",
            logger=False,        # Disable logging; adjust as needed.
            enable_checkpointing=True,  # Enable checkpointing; adjust as needed.
            callbacks=callbacks   # Pass any provided callbacks.
        )

        # Assign the loss function. If not provided, it should be handled within TimeSeriesClassificationModule or model.
        self.loss_fn = loss_fn

        # Initialize the MACNNModel with the provided hyperparameters.
        self.model = MACNN(
            in_channels=n_channels,
            filters=filters,
            reduction_factor=reduction_factor,
            n_classes=n_classes
        )

        # Wrap the model and loss function in a TimeSeriesClassificationModule for Lightning compatibility.
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn, lr=lr)

        # If verbosity is enabled, print the model summary.
        if verbose:
            print(self.model)

    def fit(self, datamodule):
        """
        Train the MACNN classifier on the provided training data.

        Parameters
        ----------
        datamodule : TimeSeriesDataModule
            A Lightning DataModule object that handles the dataset for training.

        Returns
        -------
        self : MACNNClassifier
            Returns the instance to allow method chaining.
        """
        # Start the training process using the Lightning Trainer.
        self.trainer.fit(model=self.module, datamodule=datamodule)
        return self

    def predict(self, datamodule):
        """
        Generate predictions using the trained MACNN classifier on the given data.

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

    def predict_proba(self, datamodule):
        """
        Generate class probability predictions using the trained MACNN classifier on the given data.

        Parameters
        ----------
        datamodule : TimeSeriesDataModule
            A Lightning DataModule object that handles the dataset for prediction.

        Returns
        -------
        torch.Tensor
            The predicted class probabilities for the input data.
        """
        # Perform prediction using the Lightning Trainer.
        pred = self.trainer.predict(self.module, datamodule)

        # Concatenate the list of prediction tensors into a single tensor.
        pred = torch.cat(pred)

        return pred

    def test(self, datamodule):
        """
        Evaluate the MACNN classifier on the test data.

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
