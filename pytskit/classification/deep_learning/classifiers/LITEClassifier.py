"""Light Inception with boosTing tEchniques for Time Series Classification"""
from pytskit._not_included import require_model

from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.lite import LITE
import lightning as L
import torch

class LITEClassifier(DeepLearningClassifier):
    """
    Light Inception with boosTing tEchniques for Time Series Classification.

    Note that this classifier does not implement the boosing techniques in [1], only the network.

    Parameters
    ----------
    n_classes (int, optional): 
        Number of output classes for classification. Default is 7.
    input_shape (tuple): 
        Shape of the input data as (n_samples, n_channels, n_timepoints).
    loss_fn (callable, optional): 
        Loss function for training. If None, a default loss function will be used.
    batch_size (int, optional): 
        Batch size for training. Default is 64.
    n_filters (int, optional): 
        Number of filters in convolutional layers. Default is 32.
    kernel_size (int, optional): 
        Base kernel size for convolutional layers. Default is 41.
    n_epochs (int, optional): 
        Number of training epochs. Default is 1500.
    increasing_kernel_sizes (list of int, optional): 
        Sizes of hand-crafted increasing kernels. Default is [2,4,8,16,32,64].
    decreasing_kernel_sizes (list of int, optional): 
        Sizes of hand-crafted decreasing kernels. Default is [2,4,8,16,32,64].
    peak_kernel_sizes (list of int, optional): 
        Sizes of hand-crafted peak kernels. Default is [6,12,24,48,96].
    dilation (int, optional): 
        Dilation of the convolutions. Default is 1.
    use_custom_filters (bool, optional): 
        If True, uses custom filters in InceptionModule. Default is True.
    use_multiplexing (bool, optional): 
        If True, uses multiple convolutions with different kernel sizes. Default is True.

    References
    ----------
    [1] A. Ismail-Fawaz, M. Devanne, S. Berretti, J. Weber and G. Forestier, 
        "LITE: Light Inception with boosTing tEchniques for Time Series Classification," 
        2023 IEEE 10th International Conference on Data Science and Advanced Analytics (DSAA), 
        Thessaloniki, Greece, 2023, pp. 1-10, doi: 10.1109/DSAA60987.2023.10302569.

    """
    def __init__(
        self,
        n_classes=7,
        input_shape=None,
        loss_fn=None,
        batch_size=64,
        n_filters=32,
        kernel_size=40,
        n_epochs=1500,
        increasing_kernel_sizes=[2,4,8,16,32,64],
        decreasing_kernel_sizes=[2,4,8,16,32,64],
        peak_kernel_sizes=[6,12,24,48,96],
        dilation=1,
        use_custom_filters=True,
        use_multiplexing=True,
    ):
        require_model("LITE")
        
        (n_samples, n_channels, n_timepoints) = input_shape
        self.n_classes = n_classes

        self.n_filters = n_filters
        self.use_custom_filters = use_custom_filters
        self.use_multiplexing = use_multiplexing

        self.kernel_size = kernel_size

        self.batch_size = batch_size
        self.n_epochs = n_epochs

        self.trainer = L.Trainer(max_epochs=self.n_epochs, accelerator="auto")

        self.model = LITE(
            in_channels=n_channels,
            filters=n_filters,
            kernel_size=kernel_size,
            dilation=dilation,
            n_classes=n_classes,
            increasing_kernel_sizes=increasing_kernel_sizes,
            decreasing_kernel_sizes=decreasing_kernel_sizes,
            peak_kernel_sizes=peak_kernel_sizes
        )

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