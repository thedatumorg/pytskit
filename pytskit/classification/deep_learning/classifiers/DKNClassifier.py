from pytskit._not_included import require_model
from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.dkn import DenselyKnowledgeAwareNetwork
from pytskit.utils.helpers.tools import create_directory
import lightning as L
import torch
from torch import nn


class DKNClassifier(DeepLearningClassifier):
    """
    DKNClassifier is a time series classification model that wraps around the Densely 
    Knowledge Aware Network (DKN), designed for time series data. This classifier is built 
    using PyTorch Lightning to facilitate scalable and flexible training of deep learning models. 
    
    Parameters
    ----------
    loss_fn : The loss function used to compute training loss. If None, 
      a default loss function will be used.
    input_shape : Shape of the input time series data, specified as (n_samples, 
      n_channels, n_timepoints).
    n_classes: Number of target classes for classification.
    embed_dim : Dimension of embeddings/features used in the convolutional and 
      transformer blocks.
    num_heads : Number of attention heads in each transformer block.
    ff_dim (int: Dimension of the feed-forward network in transformer blocks.
    dropout : Dropout rate for regularization in the transformer blocks.
    epochs : Number of training epochs.
    save_directory : Directory where the model checkpoints and logs will be saved.
    """
    def __init__(self,
                 loss_fn=None,
                 input_shape=None, 
                 n_classes=10,  
                 embed_dim=64, 
                 num_heads=4, 
                 ff_dim=128, 
                 dropout=0.1,
                 epochs=1000,
                 save_directory=None
        ):
        require_model("DKN")
        
        self.name = 'DKNClassifier'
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
        self.model = DenselyKnowledgeAwareNetwork(
            in_channels=n_channels,
            embed_dim=embed_dim,
            num_heads=num_heads,
            ff_dim=ff_dim,
            n_classes=n_classes,
            dropout=0.1
        )  

        self.loss_fn = loss_fn

        # Wrap the model and loss function in a TimeSeriesClassificationModule for Lightning compatibility.
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)


    def fit(self, datamodule):
        """
        Train the DKN classifier on the provided training data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for training.

        Returns
        -------
        self : DKNClassifier
            Returns the instance itself to allow method chaining.
        """
        self.trainer.fit(model=self.module, datamodule=datamodule)
        return self

    def predict(self, datamodule):
        """
        Generate predictions using the trained DKN classifier on the given data.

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
        Generate class probability predictions using the trained DKN classifier on the given data.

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
        Evaluate the DKN classifier on the test data.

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