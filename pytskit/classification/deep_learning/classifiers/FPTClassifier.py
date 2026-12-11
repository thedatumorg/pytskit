from pytskit._not_included import require_model
from pytskit.classification.deep_learning.classifiers.deep_learning_classifier import DeepLearningClassifier
from pytskit.classification.deep_learning.torch_models.tsmodule import TimeSeriesClassificationModule
from pytskit.classification.deep_learning.torch_models.fpt import FPT_OFA
import lightning.pytorch as L
import torch


class FPTClassifier(DeepLearningClassifier):
    """
        Classifier wrapper for FPT_OFA time series model.

        Parameters
        ----------
        n_classes : int
            Number of output classes.
        input_shape : tuple
            Shape of input data as (n_samples, n_channels, n_timepoints).
        loss_fn : callable
            Loss function to use.
        batch_size : int
            Batch size.
        n_epochs : int
            Number of training epochs.
        d_model : int
            Transformer embedding dimension.
        gpt_layers : int
            Number of GPT2 layers.
        dropout : float
            Dropout rate.
        verbose : bool
            Verbosity flag.
    """
    def __init__(
        self,
        n_classes=7,
        input_shape=None,
        loss_fn=None,
        batch_size=64,
        n_epochs=100,
        d_model=768,
        gpt_layers=6,
        dropout=0.1,
        verbose=False,
    ):
        
        require_model("One-Fits-All (GPT4TS)")
        n_samples, n_channels, n_timepoints = input_shape
        self.n_classes = n_classes
        self.verbose = verbose
        self.batch_size = batch_size
        self.n_epochs = n_epochs

        self.trainer = L.Trainer(
            max_epochs=self.n_epochs,
            accelerator="auto",
            logger=verbose,
            enable_model_summary=verbose,
        )

        self.model = FPT_OFA(
            seq_len=n_timepoints,
            pred_len=0,
            d_model=d_model,
            d_ff=d_model,
            gpt_layers=gpt_layers,
            enc_in=n_channels,
            c_out=n_classes,
            dropout=dropout,
            num_classes=n_classes
        )

        self.loss_fn = loss_fn or torch.nn.CrossEntropyLoss()
        self.module = TimeSeriesClassificationModule(self.model, self.loss_fn)

    def fit(self, datamodule):
        """
        Train the FPT classifier on the provided training data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for training.

        Returns
        -------
        self : FPTClassifier
            Returns the instance itself to allow method chaining.
        """
        self.trainer.fit(model=self.module, datamodule=datamodule)

    def predict(self, datamodule):
        """
        Generate predictions using the trained FPT classifier on the given data.

        Parameters
        ----------
        datamodule : DataModule
            A Lightning DataModule object that handles the dataset for prediction.

        Returns
        -------
        torch.Tensor
            The predicted class indices for the input data.
        """
        pred_logits = self.trainer.predict(self.module, datamodule)
        pred_logits = torch.cat(pred_logits)
        _, pred = torch.topk(pred_logits, k=1, dim=1)
        return pred.squeeze()

    def test(self, datamodule):
        return self.trainer.test(dataloaders=datamodule, model=self.module)
