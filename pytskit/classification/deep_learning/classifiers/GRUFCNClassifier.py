# Import necessary modules from the pytskit package and other dependencies.
from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.gru_fcn import GRU_FCN
import torch

# Import Lightning (formerly known as PyTorch Lightning) for streamlined model training.
import lightning as L

# Configure PyTorch to utilize high precision for matrix multiplications, enhancing computational performance.
# This setting optimizes the tensor operations for better accuracy and speed.
torch.set_float32_matmul_precision('high')

class GRUFCNClassifier(DeepLearningClassifier):
    """
    A classifier for time-series data using a combination of Gated Recurrent Units (GRU) and Fully Convolutional Networks (FCN).

    This class inherits from `DeepLearningClassifier` and leverages a GRU-FCN architecture for time-series classification tasks.

    Parameters
    ----------
    input_shape : tuple, optional
        Shape of the input data in the format (n_samples, n_channels, seq_len).
    n_classes : int, default=7
        Number of output classes for classification.
    hidden_size : int, default=100
        Number of features in the hidden state of the GRU.
    rnn_layers : int, default=1
        Number of recurrent layers in the GRU.
    bidirectional : bool, default=False
        If `True`, makes the GRU bidirectional.
    rnn_dropout : float, default=0.8
        Dropout probability for the GRU layers.
    fc_dropout : float, default=0.0
        Dropout probability for the fully connected layers.
    conv_layers : list of int, default=[128, 256, 128]
        Number of convolutional filters for each convolutional layer.
    kernel_sizes : list of int, default=[7, 5, 3]
        Kernel sizes for each convolutional layer.
    se_ratio : int, default=0
        Squeeze-and-Excitation ratio for channel-wise attention.
    epochs : int, default=1000
        Number of epochs to train the model.
    loss_fn : callable, optional
        Loss function to optimize. If `None`, a default loss function is used.
    shuffle : bool, default=True
        If `True`, shuffles the data during training.

    Attributes
    ----------
    name : str
        Name of the classifier.
    epochs : int
        Number of training epochs.
    trainer : lightning.Trainer
        Lightning Trainer instance for managing the training loop.
    model : GRU_FCN
        The GRU-FCN model instance.
    loss_fn : callable
        The loss function used for training.
    module : TimeSeriesClassificationModule
        A Lightning module encapsulating the model and loss function.
    """

    def __init__(self,
                 input_shape=None,
                 n_classes=7,
                 hidden_size=100,
                 rnn_layers=1,
                 bidirectional=False,
                 rnn_dropout=0.8,
                 fc_dropout=0.0,
                 conv_layers=[128, 256, 128],
                 kernel_sizes=[7, 5, 3],
                 se_ratio=0,
                 epochs=1000,
                 loss_fn=None,
                 shuffle=True
                 ):
        """
        Initializes the GRUFCNClassifier with the specified parameters.

        Parameters
        ----------
        All parameters are described in the class docstring.
        """
        self.name = 'GRUFCNClassifier'
        self.epochs = epochs

        # Initialize the Lightning Trainer with specified epochs and GPU acceleration.
        self.trainer = L.Trainer(
            max_epochs=self.epochs,
            accelerator="gpu",
            devices=1,
            strategy="auto"
        )

        # Unpack the input shape tuple.
        (n_samples, n_channels, seq_len) = input_shape

        # Initialize the GRU-FCN model with the provided hyperparameters.
        self.model = GRU_FCN(
            c_in=n_channels,
            c_out=n_classes,
            seq_len=seq_len if shuffle else None,
            hidden_size=hidden_size,
            rnn_layers=rnn_layers,
            bidirectional=bidirectional,
            rnn_dropout=rnn_dropout,
            fc_dropout=fc_dropout,
            conv_layers=conv_layers,
            kss=kernel_sizes,
            se=se_ratio,
            shuffle=shuffle
        )

        self.loss_fn = loss_fn

        # Wrap the model and loss function in a TimeSeriesClassificationModule for Lightning compatibility.
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)

    def fit(self, datamodule):
        """
        Train the GRU-FCN classifier on the provided training data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for training.

        Returns
        -------
        None
        """
        self.trainer.fit(model=self.module, datamodule=datamodule)

    def predict(self, datamodule):
        """
        Generate predictions using the trained GRU-FCN classifier on the given data.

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
        Evaluate the GRU-FCN classifier on the test data.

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
