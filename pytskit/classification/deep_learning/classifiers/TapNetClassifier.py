from pytskit._not_included import require_model
import torch
import torch.optim as optim
import lightning as L

from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.tapnet import TapNet

__all__ = ["TapNetClassifier"]
__author__ = ["MarkKikta"]

class TapNetClassifier(DeepLearningClassifier):
    """
    Temporal Attentive Prototypical Network (TapNet) classifier.

    This is a high-level wrapper around the underlying TapNet PyTorch model and a
    PyTorch Lightning training loop. It follows the same design style as other
    deep learning classifiers in the pytskit library (e.g., OmniScaleCNN, FlowFormer),
    and is intended for time series classification tasks.

    The classifier expects input data in the shape ``(n_samples, n_channels, n_timepoints)``,
    and produces class predictions or class probabilities for ``n_classes`` target labels.

    Parameters
    ----------
    input_shape : tuple[int, int, int]
        Shape of the input time series as ``(n_samples, n_channels, n_timepoints)``.
    n_classes : int
        Number of target classes.
    alpha : float, optional (default=1.5)
        Scaling factor that balances feature learning and prototype learning within TapNet.
    num_groups : int, optional (default=3)
        Number of groups (branches) for grouped convolutions in the TapNet backbone.
    dilation : int, optional (default=1)
        Dilation factor for temporal convolutions.
    paddings : list[int], optional (default=[0, 0, 0])
        Padding sizes for each convolutional layer.
    filters : list[int], optional (default=[256, 256, 128])
        Number of convolutional filters for each temporal convolution layer.
    kernels : list[int], optional (default=[8, 5, 3])
        Kernel sizes for each temporal convolution layer.
    lstm_dim : int, optional (default=128)
        Hidden dimensionality of the LSTM component inside TapNet.
    layers : list[int], optional (default=[500, 300])
        Sizes of fully connected layers applied on top of learned representations.
    att_dim : int, optional (default=128)
        Dimensionality of attention layers for prototype learning.
    use_ss : bool, optional (default=False)
        Whether to use self-supervised (SS) auxiliary tasks within TapNet.
    ss_att_dim : int, optional (default=128)
        Attention dimensionality for self-supervised branches, if enabled.
    loss_fn : callable or None, optional (default=None)
        Custom loss function. If ``None``, a default loss (e.g., cross-entropy) is
        typically used inside the TapNetModule.
    epochs : int, optional (default=3000)
        Maximum number of training epochs for the PyTorch Lightning Trainer.

    Attributes
    ----------
    name : str
        Name identifier for the classifier, e.g., ``"TapNetClassifier"``.
    epochs : int
        Maximum number of training epochs used by the Lightning Trainer.
    trainer : pytorch_lightning.Trainer
        PyTorch Lightning Trainer instance handling the training / evaluation loops.
    model : TapNet
        Underlying TapNet model that operates on time series tensors.
    module : TapNetModule
        Lightning-compatible wrapper that bundles the model and the loss function.
    loss_fn : callable or None
        Loss function used during training, if provided.
    """
    
    def __init__(self, input_shape, n_classes, alpha=1.5, num_groups=3, dilation=1, paddings=[0,0,0], filters=[256,256,128], kernels=[8,5,3], lstm_dim=128, layers=[500,300], att_dim=128, use_ss=False, ss_att_dim=128, loss_fn=None, epochs=3000):
        require_model("TapNet")
        self.name = 'TapNetClassifier'
        self.epochs = epochs

        (n_samples, n_channels, n_timepoints) = input_shape

        self.trainer = L.Trainer(
            max_epochs=self.epochs,
            accelerator="cpu", 
            devices=1, 
            strategy="auto"
        )

        self.model = TapNet(
            num_channels=n_channels, 
            length=n_timepoints, 
            num_classes=n_classes, 
            alpha=alpha, 
            num_groups=num_groups, 
            dilation=dilation, 
            paddings=paddings, 
            filters=filters, 
            kernels=kernels, 
            lstm_dim=lstm_dim, 
            layers=layers, 
            att_dim=att_dim, 
            use_ss=use_ss, 
            ss_att_dim=ss_att_dim
        )
        self.loss_fn = loss_fn

        # Wrap the model and loss function in a TapNetModule for Lightning compatibility.
        self.module = TapNetModule(self.model, self.loss_fn)

    def fit(self, datamodule):
        """
        Train the TapNet classifier on the provided training data.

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
        Generate predictions using the trained TapNet classifier on the given data.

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
        Generate class probability predictions using the trained TapNet classifier on the given data.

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
        Evaluate the TapNet classifier on the test data.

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
    
# Bespoke lightning module for this classificier.
# No support for semi-supervised learning.
class TapNetModule(TimeSeriesClassificationModule):
    def __init__(self,classifier,loss_fn,lr=1e-3,use_ss=False):
        super(TapNetModule,self).__init__(classifier,loss_fn,lr=1e-3)
        self.use_ss=use_ss

    def forward(self,inputs,target,unlabeled_inputs=None):
        if self.use_ss and unlabeled_inputs is not None:
            return self.model(inputs,target,unlabeled_inputs)
        else:
            return self.model(inputs,target)
    
    def training_step(self,batch,batch_idx):
        inputs,target = batch
        pred = self.model(inputs, target)
        loss = self.loss_fn(pred,target.long())
        self.log("train_loss",loss,prog_bar=True)
        return loss
    
    def predict_step(self, batch,batch_idx):
        inputs,target = batch
        output = self.model(inputs,target)
        pred = output
        return pred
    
    def test_step(self, batch,batch_idx):
        inputs,target = batch
        output = self(inputs,target)
        pred = output
        return pred
    
    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(),lr=self.lr)
        return optimizer