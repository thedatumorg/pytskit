import torch
import lightning
import torch.nn as nn
from lightning import Trainer
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.FlowFormer import FlowformerClassiregressor

class FlowFormerClassifier(DeepLearningClassifier):
    """
    FlowFormer-based Classifier for Time Series Data.
    
    This classifier extends TimeSeriesClassifier and uses the FlowformerClassiregressor 
    model for time series classification.
    
    Parameters
    ----------
    loss_fn : nn.Module, default=None
        The loss function to be used for training.
    input_shape : tuple
        The shape of the input data (n_samples, n_channels, n_timepoints).
    n_classes : int, default=7
        The number of output classes.
    epochs : int, default=1000
        The number of training epochs.
    d_model : int, default=512
        The dimensionality of the model.
    n_heads : int, default=8
        The number of attention heads.
    num_layers : int, default=3
        The number of encoder layers.
    d_ff : int, default=512
        The dimensionality of the feedforward network.
    dropout : float, default=0.1
        The dropout rate.
    pos_encoding : str, default='fixed'
        The type of positional encoding ('fixed' or 'learnable').
    activation : str, default='gelu'
        The activation function ('gelu' or 'relu').
    norm : str, default='BatchNorm'
        The normalization method.
    freeze : bool, default=False
        Whether to freeze certain parts of the model.
    factor : int, default=5
        Scaling factor for the attention mechanism.
    """

    def __init__(
        self,
        loss_fn=None,
        input_shape=None,
        n_classes=7,
        epochs=100,
        d_model=512,
        n_heads=8,
        num_layers=3,
        d_ff=512,
        dropout=0.1,
        pos_encoding='fixed',
        activation='gelu',
        norm='BatchNorm',
        freeze=False,
        factor=5,
    ):
        # Set the name of the classifier
        self.name = "FlowFormer Classifier"

        # Ensure input_shape is provided
        if input_shape is None:
            raise ValueError("input_shape must be provided as (n_samples, n_channels, n_timepoints).")
        n_samples, n_channels, n_timepoints = input_shape

        # Store key attributes
        self.model_name = "flowformer"
        self.epochs = epochs
        self.trainer = Trainer(max_epochs=self.epochs)

        # Initialize the FlowformerClassiregressor model
        self.model = FlowformerClassiregressor(
            feat_dim=n_channels,
            max_len=n_timepoints,
            d_model=d_model,
            n_heads=n_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            num_classes=n_classes,
            dropout=dropout,
            pos_encoding=pos_encoding,
            activation=activation,
            norm=norm,
            freeze=freeze,
            factor=factor
        )

        # Initialize the loss function
        self.loss_fn = loss_fn if loss_fn is not None else nn.CrossEntropyLoss()

        # Wrap the model and loss function into a Lightning module
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)

    def fit(self, datamodule):
        """
        Train the model using the provided data module.
        
        Parameters
        ----------
        datamodule : LightningDataModule
            The data module containing training data.
        """
        self.trainer.fit(model=self.module, datamodule=datamodule)

    def predict(self, datamodule):
        """
        Predict the output using the trained model and provided data module.
        
        Parameters
        ----------
        datamodule : LightningDataModule
            The data module containing data for prediction.
        
        Returns
        -------
        array-like
            The predictions made by the model.
        """
        pred = self.trainer.predict(self.module, datamodule)
        pred = torch.cat(pred)
        _, pred = torch.topk(pred, k=1, dim=1)
        return pred

    def test(self, datamodule):
        """
        Test the model using the provided data module.
        
        Parameters
        ----------
        datamodule : LightningDataModule
            The data module containing test data.
        
        Returns
        -------
        dict
            The test results.
        """
        return self.trainer.test(dataloaders=datamodule, model=self.module)
