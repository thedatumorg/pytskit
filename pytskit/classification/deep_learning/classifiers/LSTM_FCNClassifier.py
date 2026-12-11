# Import necessary modules from the pytskit package and other dependencies.

from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier

from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.lstm_fcn import _RNN_FCN_Base as LSTM_FCN

# Import Lightning (formerly known as PyTorch Lightning) for streamlined model training.
import lightning as L

# Import PyTorch for tensor operations.
import torch

class LSTM_FCNClassifier(DeepLearningClassifier):
    """
    A classifier for time-series data using a combination of Long Short-Term Memory (LSTM) and Fully Convolutional Networks (FCN).
    
    This class inherits from `DeepLearningClassifier` and leverages an LSTM-FCN architecture for time-series classification tasks.

    Parameters
    ----------
    loss_fn : callable, optional
        Loss function to optimize. If `None`, a default loss function is used.
    input_shape : tuple, optional
        Shape of the input data in the format (n_samples, n_channels, n_timepoints).
    n_classes : int, default=7
        Number of output classes for classification.
    epochs : int, default=1000
        Number of epochs to train the model.
    attention : bool, default=False
        If `True`, includes an attention mechanism in the model.
    
    Attributes
    ----------
    name : str
        Name of the classifier.
    epochs : int
        Number of training epochs.
    trainer : lightning.Trainer
        Lightning Trainer instance for managing the training loop.
    model : LSTM_FCN
        The LSTM-FCN model instance.
    loss_fn : callable
        The loss function used for training.
    module : TimeSeriesClassificationModule
        A Lightning module encapsulating the model and loss function.
    """
    
    def __init__(
            self,
            loss_fn=None,
            input_shape=None,
            n_classes=7,
            epochs=1000,
            attention=False
        ):
        """
        Initializes the LSTM_FCNClassifier with the specified parameters.

        Parameters
        ----------
        All parameters are described in the class docstring.
        """
        # Set the name of the classifier.
        self.name = 'LSTM_FCN Deep Learning Classifier'

        # Initialize the number of epochs. 
        self.epochs = epochs

        # Initialize the Lightning Trainer with a fixed number of maximum epochs.
        self.trainer = L.Trainer(max_epochs=epochs)

        # Unpack the input shape tuple.
        (n_samples, n_channels, n_timepoints) = input_shape

        # Print the sequence length for debugging or informational purposes.
        print(f"seqLen: {n_timepoints}")

        # Initialize the LSTM-FCN model with the provided hyperparameters.
        # The `attention` parameter is set to True regardless of the input argument.
        # Ensure this behavior is intended.
        self.model = LSTM_FCN(
            c_in=n_channels,
            seq_len=n_timepoints,
            c_out=n_classes,
            attention= attention,          
            multiheaded=False
        )

        # Assign the loss function.
        self.loss_fn = loss_fn

        # Wrap the model and loss function in a TimeSeriesClassificationModule for Lightning compatibility.
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)

    def fit(self, datamodule):
        """
        Train the LSTM-FCN classifier on the provided training data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for training.

        Returns
        -------
        None
        """
        # Start the training process using the Lightning Trainer.
        self.trainer.fit(model=self.module, datamodule=datamodule)

    def predict(self, datamodule):
        """
        Generate predictions using the trained LSTM-FCN classifier on the given data.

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

    def test(self, datamodule):
        """
        Evaluate the LSTM-FCN classifier on the test data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for testing.

        Returns
        -------
        list of dict
            A list containing dictionaries of test metrics, such as loss and accuracy.
        """
        # Perform testing using the Lightning Trainer.
        return self.trainer.test(dataloaders=datamodule, model=self.module)
