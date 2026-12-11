# pytskit/classification/deep_learning/classifiers/tlenetClassifier.py

"""Temporal Linear Network (TLENet) Classifier for Time Series Classification."""

from pytskit._not_included import require_model
from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.tlenet import tlenetClassifierBackBone

from lightning import Trainer
from torch import nn
import torch


__all__ = ["tlenetClassifier"]


class tlenetClassifier(DeepLearningClassifier):
    """
    TLENet classifier wrapped in the same style as DeepLearningClassifier.

    Parameters
    ----------
    loss_fn : callable, optional (default=None)
        Loss function (defaults to CrossEntropyLoss if None).
    input_shape : tuple
        Shape of the input data (n_samples, n_channels, n_timepoints).
    n_classes : int, default=7
        Number of output classes.
    model_kwargs : dict, optional
        Extra kwargs for the TLENet backbone (currently unused).
    epochs : int, default=1000
        Number of training epochs.
    """

    def __init__(
        self,
        loss_fn=None,
        input_shape=None,
        n_classes=7,
        model_kwargs=None,
        epochs=1000,
        **kwargs,
    ):
        # Meta info
        require_model("t-LeNet")
        self.name = "tlenet Deep Learning Classifier"
        self.model_name = "tlenet"
        self.epochs = epochs

        # Lightning Trainer (same pattern as DeepLearningClassifier)
        self.trainer = Trainer(max_epochs=self.epochs)

        # input_shape is (n_samples, n_channels, n_timepoints)
        if input_shape is None or len(input_shape) != 3:
            raise ValueError(
                f"tlenetClassifier expects input_shape=(n_samples, n_channels, n_timepoints), got {input_shape}"
            )

        n_samples, n_channels, n_timepoints = input_shape
        backbone_input_shape = (n_channels, n_timepoints)  # (C, L) only

        # Build TLENet backbone
        if model_kwargs is None:
            model_kwargs = {}

        self.model = tlenetClassifierBackBone(
            input_shape=backbone_input_shape,
            nb_classes=n_classes,
            **model_kwargs,
        )

        # Loss
        self.loss_fn = loss_fn if loss_fn is not None else nn.CrossEntropyLoss()

        # LightningModule wrapper
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)

    def fit(self, datamodule):
        """
        Fit the CNN classifier to the training data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for training.
        """
        self.trainer.fit(model=self.module, datamodule=datamodule)
    
    def predict(self, datamodule):
        """
        Predict using the trained CNN classifier on the given data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for prediction.

        Returns
        -------
        list
            The predictions for the input data.
        """
        # Perform prediction using the Lightning Trainer.
        pred = self.trainer.predict(self.module, datamodule)

        # Concatenate the list of prediction tensors into a single tensor.
        pred = torch.cat(pred)

        # For each sample, select the class with the highest predicted probability.
        _, pred = torch.topk(pred, k=1, dim=1)

        return pred.squeeze(1)  # Squeeze to remove unnecessary dimensions.
        #return torch.argmax(torch.cat(self.trainer.predict(self.module, datamodule), dim=0), dim=1)
    
    def test(self, datamodule):
        """
        Test the CNN classifier on the test data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for testing.

        Returns
        -------
        dict
            The test results, including loss and accuracy.
        """
        return self.trainer.test(dataloaders=datamodule, model=self.module)