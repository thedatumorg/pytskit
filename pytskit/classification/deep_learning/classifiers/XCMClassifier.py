from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.xcm import XCM

import lightning as L

import torch

class XCMClassifier(DeepLearningClassifier):
    """
    XCMClassifier.

    This class defines the XCMClassifier which uses the XCM model for time series classification. It leverages 
    PyTorch Lightning for training and testing.

    Parameters
    ----------
    loss_fn : callable, optional
        Loss function to use for training the model.
        
    input_shape : tuple
        Shape of the input data in the form (n_samples, n_channels, n_timepoints).
        
    n_classes : int
        Number of output classes.
        
    epochs : int
        Number of training epochs.
    """
    
    def __init__(self, 
                 loss_fn=None,
                 input_shape=None,
                 n_classes=7,
                 epochs=1000):
        
        self.name = 'XCMClassifier'
        self.epochs = epochs
        self.trainer = L.Trainer(max_epochs=self.epochs, accelerator="auto")

        (n_samples, n_channels, n_timepoints) = input_shape
        
        self.model = XCM(c_in=n_channels, 
                         c_out=n_classes, 
                         seq_len=n_timepoints, 
                         nf=128, 
                         window_perc=1.0, 
                         flatten=False, 
                         custom_head=None, 
                         concat_pool=False, 
                         fc_dropout=0.0, 
                         bn=False, 
                         y_range=None)
        
        self.loss_fn = loss_fn
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)

    def fit(self, datamodule):
        """
        Fit the model to the training data.

        Parameters
        ----------
        datamodule : LightningDataModule
            Data module containing the training data.

        Returns
        -------
        None
        """
        self.trainer.fit(model=self.module, datamodule=datamodule)
    
    def predict(self, datamodule):
        """
        Predict the classes for the input data.

        Parameters
        ----------
        datamodule : LightningDataModule
            Data module containing the data to predict.

        Returns
        -------
        pred : Tensor
            Predicted classes for the input data.
        """
        pred = self.trainer.predict(self.module, datamodule)
        pred = torch.cat(pred)
        _, pred = torch.topk(pred, k=1, dim=1)
        return pred
    
    def test(self, datamodule):
        """
        Test the model on the test data.

        Parameters
        ----------
        datamodule : LightningDataModule
            Data module containing the test data.

        Returns
        -------
        List[Dict[str, Any]]
            List of dictionaries with test metrics.
        """
        return self.trainer.test(dataloaders=datamodule, model=self.module)
