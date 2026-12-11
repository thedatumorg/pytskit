from pytskit._not_included import require_model
import torch
import lightning as L

from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.h_inceptiontime import HInception



__all__ = ["HInceptionTimeClassifier", "HInceptionClassifier"]
__author__ = ["MarkKikta"]

class HInceptionTimeClassifier(DeepLearningClassifier):
    """
    A classifier for time-series data using an ensemble of H-Inception classifiers, as in
    https://doi.org/10.1109/BigData55660.2022.10020496

    Parameters
    ----------
    n_classifiers: int, default=5
        Number of H-Inception classifiers to ensemble.
    loss_fn : callable, optional
        Loss function to optimize. If `None`, a default loss function is used.
    input_shape : tuple, optional
        Shape of the input data in the format (n_samples, n_channels, n_timepoints).
    n_classes : int, default=7
        Number of output classes for classification.
    n_filters : int, default=32
        Number of filters in the convolutional layers.
    use_residual : bool, default=True
        If `True`, includes residual connections in the model.
    use_bottleneck : bool, default=True
        If `True`, includes bottleneck layers to reduce dimensionality.
    bottleneck_size : int, default=32
        Size of the bottleneck layers.
    depth : int, default=6
        Number of Inception modules in the model.
    kernel_size : int, default=40
        Size of the convolutional kernels.
    random_state : int, default=0
        Random seed for reproducibility.
    activation : str, default='linear'
        Activation function to use in the network layers.
    max_cf_length : int, default=6
        The number of hand-crafted kernels to use.
    epochs : int, default=1000
        Number of epochs to train the model.
    save_directory : str, optional
        Directory path to save model checkpoints and logs.

    Attributes
    ----------
    name : str
        Name of the classifier.
    epochs : int
        Number of training epochs.
    save_directory : str or None
        Directory path to save model checkpoints and logs.
    trainer : lightning.Trainer
        Lightning Trainer instance for managing the training loop.
    model : InceptionTime
        The InceptionTime model instance.
    loss_fn : callable
        The loss function used for training.
    module : TimeSeriesClassificationModule
        A Lightning module encapsulating the model and loss function.
    """

    def __init__(self,
                 n_classifiers=5,
                 loss_fn=None,
                 input_shape=None,
                 n_classes=7,
                 n_filters=32,
                 use_residual=True,
                 use_bottleneck=True,
                 bottleneck_size=32,
                 depth=6,
                 kernel_size=40,
                 random_state=0,
                 activation='linear',
                 max_cf_length=6,
                 epochs=1500,
                 save_directory=None):
        
        require_model("H-InceptionTime")
        self.name = 'HInceptionTimeClassifier'
        self.epochs = epochs
        self.save_directory = save_directory
        self.loss_fn = loss_fn

        self.classifiers = []
        for i in range(n_classifiers):
            classifier = HInceptionClassifier(loss_fn=loss_fn,
                 input_shape=input_shape,
                 n_classes=n_classes,
                 n_filters=n_filters,
                 use_residual=use_residual,
                 use_bottleneck=use_bottleneck,
                 bottleneck_size=bottleneck_size,
                 depth=depth,
                 kernel_size=kernel_size,
                 random_state=random_state,
                 activation=activation,
                 max_cf_length=max_cf_length,
                 epochs=epochs,
                 save_directory=save_directory)
            self.classifiers.append(classifier)

    def fit(self, datamodule):
        """
        Train each H-Inception classifier on the provided training data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for training.

        Returns
        -------
        self : H-InceptionTimeClassifier
            Returns the instance itself to allow method chaining.
        """
        for classifier in self.classifiers:
            classifier.fit(datamodule)
        return self

    def predict(self, datamodule):
        """
        Generate predictions using the trained H-InceptionTime classifier on the given data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for prediction.

        Returns
        -------
        torch.Tensor
            The predicted class indices for the input data.
        """

        pred = self.predict_proba(datamodule)

        # For each sample, select the class with the highest predicted probability.
        _, pred = torch.topk(pred, k=1, dim=1)
        
        return pred

    def predict_proba(self, datamodule):
        """
        Return the average class probability predictions using the trained H-Inception classifiers on the given data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for prediction.

        Returns
        -------
        torch.Tensor
            The predicted class probabilities for the input data.
        """

        pred = None
        for classifier in self.classifiers:
            if pred is None:
                pred = classifier.predict_proba(datamodule)
            else:
                pred += classifier.predict_proba(datamodule)

        pred /= len(self.classifiers)
        
        return pred

class HInceptionClassifier(DeepLearningClassifier):
    """
    A classifier for time-series data using the H-Inception architecture, as in
    https://doi.org/10.1109/BigData55660.2022.10020496

    Parameters
    ----------
    loss_fn : callable, optional
        Loss function to optimize. If `None`, a default loss function is used.
    input_shape : tuple, optional
        Shape of the input data in the format (n_samples, n_channels, n_timepoints).
    n_classes : int, default=7
        Number of output classes for classification.
    n_filters : int, default=32
        Number of filters in the convolutional layers.
    use_residual : bool, default=True
        If `True`, includes residual connections in the model.
    use_bottleneck : bool, default=True
        If `True`, includes bottleneck layers to reduce dimensionality.
    bottleneck_size : int, default=32
        Size of the bottleneck layers.
    depth : int, default=6
        Number of Inception modules in the model.
    kernel_size : int, default=40
        Size of the convolutional kernels.
    random_state : int, default=0
        Random seed for reproducibility.
    activation : str, default='linear'
        Activation function to use in the network layers.
    max_cf_length : int, default=6
        The number of hand-crafted kernels to use.
    epochs : int, default=1000
        Number of epochs to train the model.
    save_directory : str, optional
        Directory path to save model checkpoints and logs.

    Attributes
    ----------
    name : str
        Name of the classifier.
    epochs : int
        Number of training epochs.
    save_directory : str or None
        Directory path to save model checkpoints and logs.
    trainer : lightning.Trainer
        Lightning Trainer instance for managing the training loop.
    model : InceptionTime
        The InceptionTime model instance.
    loss_fn : callable
        The loss function used for training.
    module : TimeSeriesClassificationModule
        A Lightning module encapsulating the model and loss function.
    """

    def __init__(self,
                 loss_fn=None,
                 input_shape=None,
                 n_classes=7,
                 n_filters=32,
                 use_residual=True,
                 use_bottleneck=True,
                 bottleneck_size=32,
                 depth=6,
                 kernel_size=40,
                 random_state=0,
                 activation='linear',
                 max_cf_length=6,
                 epochs=1000,
                 save_directory=None
        ):
        require_model("H-InceptionTime")
        self.name = 'HInceptionClassifier'
        self.epochs = epochs
        self.save_directory = save_directory

        # Initialize the Lightning Trainer with specified epochs, accelerator (aything other than 
        # cpu crashes on Apple silicon), and save directory.
        self.trainer = L.Trainer(
            max_epochs=self.epochs,
            accelerator="cpu", 
            devices=1, 
            strategy="auto",
            default_root_dir=self.save_directory
        )

        # Initialize the InceptionTime model with the provided hyperparameters.
        self.model = HInception(
            input_shape=input_shape,
            n_classes=n_classes,
            n_filters=n_filters,
            use_bottleneck=use_bottleneck,
            use_residual=use_residual,
            bottleneck_size=bottleneck_size,
            depth=depth,
            kernel_size=kernel_size,
            activation=activation,
            random_state=random_state,
            max_cf_length=max_cf_length
        )
        self.loss_fn = loss_fn

        # Wrap the model and loss function in a TimeSeriesClassificationModule for Lightning compatibility.
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)


    def fit(self, datamodule):
        """
        Train the H-Inception classifier on the provided training data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for training.

        Returns
        -------
        self : H-InceptionClassifier
            Returns the instance itself to allow method chaining.
        """
        self.trainer.fit(model=self.module, datamodule=datamodule)
        return self

    def predict(self, datamodule):
        """
        Generate predictions using the trained H-Inception classifier on the given data.

        Parameters
        ----------
        datamodule : DataModule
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
        
        return pred

    def predict_proba(self, datamodule):
        """
        Generate class probability predictions using the trained H-Inception classifier on the given data.

        Parameters
        ----------
        datamodule : DataModule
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
        Evaluate the H-Inception classifier on the test data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for testing.

        Returns
        -------
        list of dict
            A list containing dictionaries of test metrics, such as loss and accuracy.
        """
        return self.trainer.test(dataloaders=datamodule, model=self.module)
