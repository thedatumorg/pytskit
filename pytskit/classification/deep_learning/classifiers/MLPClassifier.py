"""Multi-Layer Perceptron (MLP) Classifier for Time Series Classification.

This class implements a Multi-Layer Perceptron (MLP) for time series classification tasks,
integrating with PyTorch Lightning for efficient model training and evaluation.

"""


from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier

from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.mlp import MLP

# Import Lightning and PyTorch for model training and tensor operations.
import lightning as L
import torch

class MLPClassifier(DeepLearningClassifier):
    """
    Multi-Layer Perceptron (MLP) Classifier for time series data.

    This classifier leverages an MLP architecture for time series classification tasks,
    utilizing PyTorch Lightning for efficient model training and evaluation.

    Parameters
    ----------
    loss_fn : callable
        The loss function to optimize. If `None`, a default loss function is used.
    input_shape : tuple
        Shape of the input data in the format (n_samples, n_channels, n_timepoints).
    n_classes : int, 
        Number of output classes for classification.
    model_kwargs : dict, optional (default=None)
        Additional keyword arguments to pass to the MLP model.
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
    model : MLP
        The MLP model instance.
    module : TimeSeriesClassificationModule
        A Lightning module encapsulating the model and loss function.

    Examples
    --------
    >>> from pytskit.classification.deep_learning.mlp import MLPClassifier
    >>> from pytskit.datasets import load_unit_test
    >>> X_train, y_train = load_unit_test(split="train")
    >>> X_test, y_test = load_unit_test(split="test")
    >>> mlp_classifier = MLPClassifier(epochs=3)  # doctest: +SKIP
    >>> mlp_classifier.fit(X_train)       # doctest: +SKIP
    MLPClassifier(...)
    """

    def __init__(
            self,
            loss_fn=None,
            input_shape=None,
            n_classes=None,
        
            layers=[500, 500, 500],
            ps=[0.1, 0.1, 0.2],
            act='relu',
            use_bn=False,
            bn_final=False,
            lin_first=False,
            fc_dropout=0.,
            epochs=1000
        ):
        """
        Initializes the MLPClassifier with the specified parameters.

        Parameters
        ----------
        loss_fn : callable
            The loss function to optimize during training.
        input_shape : tuple
            The shape of the input data, in the format (n_samples, n_channels, n_timepoints).
        n_classes : int, 
            Number of output classes for classification.
        model_kwargs : dict, optional
            Additional keyword arguments for the MLP model.
        epochs : int, default=1000
            Number of epochs to train the model.
        """
        # Set the name of the classifier.
        self.name = 'MLP Deep Learning Classifier'

        # Initialize the number of epochs.
        self.epochs = epochs
        
        # Initialize the Lightning Trainer with specified epochs.
        self.trainer = L.Trainer(max_epochs=self.epochs)

        # Unpack the input shape tuple.
        (n_samples, n_channels, n_timepoints) = input_shape

        # Initialize the MLP model with the specified input and output dimensions.
        self.model = MLP(
            in_channels=n_channels, 
            seq_len=n_timepoints, 
            out_channels=n_classes, 
            layers=layers, 
            ps=ps,act=act,
            use_bn=use_bn,
            bn_final=bn_final,
            lin_first=lin_first, 
            fc_dropout=fc_dropout)

        # Assign the loss function.
        self.loss_fn = loss_fn

        # Wrap the model and loss function in a TimeSeriesClassificationModule for Lightning compatibility.
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)

    def fit(self, datamodule):
        """
        Train the MLP classifier on the provided training data.

        Parameters
        ----------
        datamodule : TimeSeriesDataModule
            A Lightning DataModule object that handles the dataset for training.

        Returns
        -------
        self : MLPClassifier
            Returns the instance itself to allow method chaining.
        """
        # Start the training process using the Lightning Trainer.
        self.trainer.fit(model=self.module, datamodule=datamodule)
        return self

    def predict(self, datamodule):
        """
        Generate predictions using the trained MLP classifier on the given data.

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
        Evaluate the MLP classifier on the test data.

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
