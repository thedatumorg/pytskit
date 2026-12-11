# Import necessary modules from the pytskit package and other dependencies.
from pytskit._not_included import require_model
from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.inceptiontime import Inception
from pytskit.utils.helpers.tools import create_directory

# Import Lightning (formerly known as PyTorch Lightning) for streamlined model training.
import lightning as L

# Import PyTorch's neural network library and torch itself.
from torch import nn
import torch

class InceptionTimeClassifier(DeepLearningClassifier):
    """
    A classifier for time-series data using the InceptionTime architecture.
    
    This class inherits from `DeepLearningClassifier` and utilizes the InceptionTime model
    for time-series classification tasks.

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
                 epochs=1000,
                 save_directory=None
        ):
        """
        Initializes the InceptionTimeClassifier with the specified parameters.

        Parameters
        ----------
        All parameters are described in the class docstring.
        """
        require_model("InceptionTime")
        self.name = 'InceptionTimeClassifier'
        self.epochs = epochs
        self.save_directory = save_directory

        # Initialize the Lightning Trainer with specified epochs, accelerator, and save directory.
        self.trainer = L.Trainer(
            max_epochs=self.epochs,
            accelerator="auto", 
            devices=1, 
            strategy="auto",
            default_root_dir=self.save_directory
        )

        # Unpack the input shape tuple.
        (n_samples, n_channels, n_timepoints) = input_shape

        # Initialize the InceptionTime model with the provided hyperparameters.
        self.model = Inception(
            input_shape=input_shape,
            n_classes=n_classes,
            n_filters=n_filters,
            use_bottleneck=use_bottleneck,
            use_residual=use_residual,
            bottleneck_size=bottleneck_size,
            depth=depth,
            kernel_size=kernel_size,
            activation=activation,
            random_state=random_state
        )
        self.loss_fn = loss_fn

        # Wrap the model and loss function in a TimeSeriesClassificationModule for Lightning compatibility.
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)


    def fit(self, datamodule):
        """
        Train the InceptionTime classifier on the provided training data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for training.

        Returns
        -------
        self : InceptionTimeClassifier
            Returns the instance itself to allow method chaining.
        """
        self.trainer.fit(model=self.module, datamodule=datamodule)
        return self

    def predict(self, datamodule):
        """
        Generate predictions using the trained InceptionTime classifier on the given data.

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
        Generate class probability predictions using the trained InceptionTime classifier on the given data.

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
        Evaluate the InceptionTime classifier on the test data.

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


class InceptionTimeEnsembleClassifier(DeepLearningClassifier):
    """
    An ensemble classifier for time-series data using multiple InceptionTime models.
    
    This class inherits from `DeepLearningClassifier` and aggregates predictions from multiple
    `InceptionTimeClassifier` instances to improve classification performance through ensembling.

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
    epochs : int, default=1000
        Number of epochs to train each model in the ensemble.
    n_models : int, default=5
        Number of InceptionTime models to include in the ensemble.
    save_directory : str, optional
        Base directory path to save model checkpoints and logs for each model in the ensemble.

    Attributes
    ----------
    loss_fn : callable
        The loss function used for training.
    input_shape : tuple
        Shape of the input data.
    n_classes : int
        Number of output classes.
    n_filters : int
        Number of filters in the convolutional layers.
    use_residual : bool
        Indicates whether residual connections are used.
    use_bottleneck : bool
        Indicates whether bottleneck layers are used.
    bottleneck_size : int
        Size of the bottleneck layers.
    depth : int
        Number of Inception modules.
    kernel_size : int
        Size of the convolutional kernels.
    random_state : int
        Random seed for reproducibility.
    activation : str
        Activation function used in the network.
    epochs : int
        Number of training epochs for each model.
    n_models : int
        Number of models in the ensemble.
    save_directory : str or None
        Base directory path to save model checkpoints and logs.
    model_list : list of InceptionTimeClassifier
        List containing instances of InceptionTimeClassifier.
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
        epochs=1000,
        n_models=5,
        save_directory=None
    ):
        """
        Initializes the InceptionTimeEnsembleClassifier with the specified parameters.

        Parameters
        ----------
        All parameters are described in the class docstring.
        """
        require_model("InceptionTime")
        self.loss_fn = loss_fn
        self.input_shape = input_shape
        self.n_classes = n_classes
        self.n_filters = n_filters
        self.use_residual = use_residual
        self.use_bottleneck = use_bottleneck
        self.bottleneck_size = bottleneck_size
        self.depth = depth
        self.kernel_size = kernel_size
        self.random_state = random_state
        self.activation = activation
        self.epochs = epochs
        self.n_models = n_models
        self.save_directory = save_directory

        # Unpack the input shape tuple.
        (n_samples, n_channels, n_timepoints) = input_shape

        # Initialize an empty list to store individual InceptionTimeClassifier models.
        self.model_list = []

        # Create and initialize each InceptionTimeClassifier in the ensemble.
        for i in range(n_models):
            # Define a unique save directory for each model in the ensemble.
            model_save_directory = f"{save_directory}inception_model_{i}/"
            
            # Create the directory if it doesn't exist.
            create_directory(model_save_directory)
            
            # Initialize an InceptionTimeClassifier with the specified parameters.
            inception_model = InceptionTimeClassifier(
                loss_fn=self.loss_fn,
                input_shape=self.input_shape,
                n_classes=self.n_classes,
                n_filters=self.n_filters,
                use_residual=self.use_residual,
                use_bottleneck=self.use_bottleneck,
                bottleneck_size=self.bottleneck_size,
                depth=self.depth,
                kernel_size=self.kernel_size,
                epochs=self.epochs,
                save_directory=model_save_directory
            )
            
            # Add the initialized model to the model list.
            self.model_list.append(inception_model)
    
    def fit(self, datamodule):
        """
        Train all InceptionTime classifiers in the ensemble on the provided training data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for training.

        Returns
        -------
        self : InceptionTimeEnsembleClassifier
            Returns the instance itself to allow method chaining.
        """
        # Iterate through each model in the ensemble and train it.
        for model in self.model_list:
            model.fit(datamodule)
        return self

    def predict(self, datamodule):
        """
        Generate ensemble predictions by aggregating predictions from all InceptionTime classifiers.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for prediction.

        Returns
        -------
        torch.Tensor
            The aggregated predicted class indices for the input data.
        """
        # Initialize an aggregate prediction tensor with zeros, matching the shape of individual predictions.
        pred_agg = torch.zeros_like(self.model_list[0].predict(datamodule))
        
        # Iterate through each model and accumulate the predicted probabilities.
        for model in self.model_list:
            pred_agg = pred_agg + model.predict_proba(datamodule)
        
        # Average the accumulated probabilities by the number of models.
        pred_agg = pred_agg / self.n_models
        
        # Select the class with the highest averaged probability for each sample.
        _, pred = torch.topk(pred_agg, k=1, dim=1)

        return pred

    def test(self, datamodule):
        """
        Evaluate the ensemble classifier on the test data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for testing.

        Returns
        -------
        list of dict
            A list containing dictionaries of test metrics for each model in the ensemble.
        """
        # Initialize a list to store test results from each model.
        test_results = []
        
        # Iterate through each model and perform testing.
        for model in self.model_list:
            result = model.test(datamodule)
            test_results.append(result)
        
        return test_results
