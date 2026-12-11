# Import the necessary modules from pytskit and other packages.
from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.cnn import CNN
import torch
# Import Lightning (formerly known as Pytorch Lightning) for model training.
import lightning as L

# Import PyTorch's neural network library. 
from torch import nn

class CNNClassifier(DeepLearningClassifier):
    """
    A classifier for time-series data using a Convolutional Neural Network (CNN).
    
    This class inherits from DeepLearningClassifier and uses a CNN for time-series classification tasks.
    
    Parameters
    ----------
    loss_fn : callable, 
        Loss function for the model. If None, a default loss function is used.
    input_shape : tuple, 
        Shape of the input data, in the format (n_samples, n_channels, n_timepoints).
    n_classes : int, default=None 
        Number of output classes for classification.
    kernel_size : int, default=7
        Size of the convolutional kernel.
    n_conv_layers : int, default=2
        Number of convolutional layers in the model.
    filter_sizes : list, optional
        A list specifying the number of filters for each convolutional layer. If None, defaults will be used.
    activation : str, default='relu'
        The activation function to use in the CNN layers. Typically 'relu' or other activation functions.
    padding : str, default='same'
        Type of padding to use for the convolutional layers. 
        'same' ensures that the output has the same size as the input.
    random_state : int, default=0
        Random seed for reproducibility.
    epochs : int, default=1000
        Number of epochs to train the model.
    """

    def __init__(self,
                 loss_fn,
                 input_shape,
                 n_classes,
                 kernel_size=7,
                 n_conv_layers=2,
                 filter_sizes=None,
                 activation='relu',
                 padding='same',
                 random_state=0,
                 epochs=1000
        ):
        """
        Initializes the CNNClassifier with the specified parameters.

        Parameters are defined in the class docstring.
        """
        self.name = 'CNNClassifier'
        self.epochs = epochs

        # Unpack the input shape tuple.
        (n_samples, n_channels, n_timepoints) = input_shape
        
        # Initialize the CNN model.
        self.model = CNN(
            in_channels=n_channels,
            out_channels=n_classes,
            kernel_size=kernel_size,
            n_conv_layers=n_conv_layers,
            filter_sizes=filter_sizes,
            activation=activation,
            padding=padding,
            random_state=random_state
        )
        self.loss_fn = loss_fn

        # Wrap the model in a TimeSeriesClassificationModule for Lightning compatibility.
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)

        # Initialize the PyTorch Lightning Trainer with GPU acceleration.
        self.trainer = L.Trainer(max_epochs=self.epochs, accelerator="gpu", devices=1, strategy="auto")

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
