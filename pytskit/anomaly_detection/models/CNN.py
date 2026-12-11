from typing import Dict
import torchinfo
import tqdm, math
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from .base import BaseDetector

from ..utils.utility import get_activation_by_name
from ..utils.torch_utility import EarlyStoppingTorch, get_gpu
from ..utils.dataset import ForecastDataset

class AdaptiveConcatPool1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.ap = torch.nn.AdaptiveAvgPool1d(1)
        self.mp = torch.nn.AdaptiveAvgPool1d(1)
    
    def forward(self, x):
        return torch.cat([self.ap(x), self.mp(x)], 1)

class CNNModel(nn.Module):
    def __init__(self,
                 n_features,
                 num_channel=[32, 32, 40],
                 kernel_size=3,
                 stride=1,
                 predict_time_steps=1,
                 dropout_rate=0.25,
                 hidden_activation='relu',
                 device='cpu'):

        # initialize the super class
        super(CNNModel, self).__init__()

        # save the default values
        self.n_features = n_features
        self.dropout_rate = dropout_rate
        self.hidden_activation = hidden_activation
        self.kernel_size = kernel_size
        self.stride = stride
        self.predict_time_steps = predict_time_steps
        self.num_channel = num_channel
        self.device = device

        # get the object for the activations functions
        self.activation = get_activation_by_name(hidden_activation)

        # initialize encoder and decoder as a sequential
        self.conv_layers = nn.Sequential()
        prev_channels = self.n_features

        for idx, out_channels in enumerate(self.num_channel[:-1]):
            self.conv_layers.add_module(
                "conv" + str(idx),
                torch.nn.Conv1d(prev_channels, self.num_channel[idx + 1], 
                self.kernel_size, self.stride))
            self.conv_layers.add_module(self.hidden_activation + str(idx),
                                    self.activation)
            self.conv_layers.add_module("pool" + str(idx), nn.MaxPool1d(kernel_size=2))
            prev_channels = out_channels

        self.fc = nn.Sequential(
            AdaptiveConcatPool1d(),
            torch.nn.Flatten(),
            torch.nn.Linear(2*self.num_channel[-1], self.num_channel[-1]),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(self.num_channel[-1], self.n_features)
        )

    def forward(self, x):
        b, l, c = x.shape
        x = x.view(b, c, l)
        x = self.conv_layers(x)     # [128, feature, 23]

        outputs = torch.zeros(self.predict_time_steps, b, self.n_features).to(self.device)
        for t in range(self.predict_time_steps):
            decoder_input = self.fc(x)
            outputs[t] = torch.squeeze(decoder_input, dim=-2)

        return outputs
    
class CNN(BaseDetector):
    """
    1D CNN forecasting-based anomaly detector.

    This detector trains a convolutional neural network to forecast the next
    `pred_len` time steps from the previous `window_size` history. Anomaly
    scores are computed as the mean squared prediction error over the forecast
    horizon, then mapped back to the original time index.

    The model is trained on a train/validation split of the input series with
    early stopping based on validation loss. At test time, the detector slides
    a forecasting window over the full series and uses the MSE between
    predicted and true values as point-wise anomaly scores.

    Parameters
    ----------
    window_size : int, default=100
        Length of the input context window used for forecasting.

    pred_len : int, default=1
        Number of future time steps to predict. The CNN outputs
        `pred_len * feats` values per window.

    batch_size : int, default=128
        Batch size used for both training and evaluation.

    epochs : int, default=50
        Maximum number of training epochs. Training may stop earlier if
        early stopping is triggered.

    lr : float, default=8e-4
        Learning rate for the Adam optimizer.

    feats : int, default=1
        Number of features (channels) in the input time series.

    num_channel : list[int], default=[32, 32, 40]
        Channel configuration for the underlying `CNNModel`. Controls the
        number of convolutional filters per layer.

    validation_size : float, default=0.2
        Fraction of the input series used as validation data. The remaining
        `(1 - validation_size)` is used for training.

    Attributes
    ----------
    model : CNNModel
        Underlying PyTorch CNN forecasting model.

    device : torch.device
        Device where the model and tensors are placed (CPU or GPU).

    optimizer : torch.optim.Optimizer
        Optimizer used to train `model` (Adam).

    scheduler : torch.optim.lr_scheduler.StepLR
        Learning rate scheduler stepping every 5 epochs with gamma=0.75.

    loss : torch.nn.Module
        Loss function used for training (MSE).

    early_stopping : EarlyStoppingTorch
        Early stopping utility monitoring validation loss.

    mu : torch.Tensor or None
        Mean of validation MSE scores (optional Gaussian modeling).

    sigma : torch.Tensor or None
        Variance of validation MSE scores (optional Gaussian modeling).

    __anomaly_score : np.ndarray or None
        Cached anomaly score array computed by `decision_function`.

    y_hats : np.ndarray or None
        (Currently unused / mostly for debugging) stores flattened predictions
        from the last call to `decision_function`, if you decide to keep it.
    """

    def __init__(
        self,
        window_size: int = 100,
        pred_len: int = 1,
        batch_size: int = 128,
        epochs: int = 50,
        lr: float = 0.0008,
        feats: int = 1,
        num_channel=None,
        validation_size: float = 0.2,
    ):
        super().__init__()
        if num_channel is None:
            num_channel = [32, 32, 40]

        self.__anomaly_score = None
        self.y_hats = None

        # Device setup
        self.cuda = True
        self.device = get_gpu(self.cuda)

        # Hyperparameters
        self.window_size = window_size
        self.pred_len = pred_len
        self.batch_size = batch_size
        self.epochs = epochs
        self.feats = feats
        self.num_channel = num_channel
        self.lr = lr
        self.validation_size = validation_size

        # Model & training components
        self.model = CNNModel(
            n_features=feats,
            num_channel=num_channel,
            predict_time_steps=self.pred_len,
            device=self.device,
        ).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=5, gamma=0.75
        )
        self.loss = nn.MSELoss()
        self.save_path = None
        self.early_stopping = EarlyStoppingTorch(
            save_path=self.save_path, patience=3
        )

        # Optional Gaussian modeling of residuals
        self.mu = None
        self.sigma = None
        self.eps = 1e-10

    def fit(self, data: np.ndarray) -> None:
        """
        Train the CNN forecasting model on a single univariate or multivariate
        time series.

        The series is split into train and validation segments along the time
        dimension. Sliding windows are constructed via `ForecastDataset`, and
        early stopping is applied based on validation loss.

        Parameters
        ----------
        data : np.ndarray of shape (T,) or (T, feats)
            Input time series used to train the forecasting model.
        """
        # Time-based split
        split_idx = int((1 - self.validation_size) * len(data))
        tsTrain = data[:split_idx]
        tsValid = data[split_idx:]

        # Build dataloaders
        train_loader = DataLoader(
            ForecastDataset(
                tsTrain, window_size=self.window_size, pred_len=self.pred_len
            ),
            batch_size=self.batch_size,
            shuffle=True,
        )

        valid_loader = DataLoader(
            ForecastDataset(
                tsValid, window_size=self.window_size, pred_len=self.pred_len
            ),
            batch_size=self.batch_size,
            shuffle=False,
        )

        # Training loop
        for epoch in range(1, self.epochs + 1):
            # -----------------
            # Train phase
            # -----------------
            self.model.train(mode=True)
            avg_loss = 0.0
            loop = tqdm.tqdm(
                enumerate(train_loader),
                total=len(train_loader),
                leave=True,
            )

            for idx, (x, target) in loop:
                x, target = x.to(self.device), target.to(self.device)

                self.optimizer.zero_grad()

                # Forward pass: model predicts pred_len * feats values
                output = self.model(x)
                output = output.view(-1, self.feats * self.pred_len)
                target = target.view(-1, self.feats * self.pred_len)

                loss = self.loss(output, target)
                loss.backward()
                self.optimizer.step()

                avg_loss += loss.cpu().item()
                loop.set_description(f"Training Epoch [{epoch}/{self.epochs}]")
                loop.set_postfix(loss=loss.item(), avg_loss=avg_loss / (idx + 1))

            self.model.eval()
            scores = []
            avg_loss = 0.0
            loop = tqdm.tqdm(
                enumerate(valid_loader),
                total=len(valid_loader),
                leave=True,
            )

            with torch.no_grad():
                for idx, (x, target) in loop:
                    x, target = x.to(self.device), target.to(self.device)

                    output = self.model(x)
                    output = output.view(-1, self.feats * self.pred_len)
                    target = target.view(-1, self.feats * self.pred_len)

                    loss = self.loss(output, target)
                    avg_loss += loss.cpu().item()

                    loop.set_description(
                        f"Validation Epoch [{epoch}/{self.epochs}]"
                    )
                    loop.set_postfix(
                        loss=loss.item(), avg_loss=avg_loss / (idx + 1)
                    )

                    mse = torch.sub(output, target).pow(2)
                    scores.append(mse.cpu())

            valid_loss = avg_loss / max(len(valid_loader), 1)
            self.scheduler.step()

            # Early stopping on validation loss
            self.early_stopping(valid_loss, self.model)

            # Optional Gaussian modeling of residual distribution
            if self.early_stopping.early_stop or epoch == self.epochs - 1:
                if len(scores) > 0:
                    scores = torch.cat(scores, dim=0)
                    self.mu = torch.mean(scores)
                    self.sigma = torch.var(scores)
                    print(self.mu.size(), self.sigma.size())
                if self.early_stopping.early_stop:
                    print("   Early stopping<<<")
                break

    def decision_function(self, data: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores for a time series using the trained CNN model.

        The detector slides a forecasting window across `data`, predicts the
        next `pred_len` time steps, and uses the mean squared error between
        predictions and ground truth as the anomaly score. Scores are then
        padded at the beginning so the final array aligns with the original
        time axis.

        Parameters
        ----------
        data : np.ndarray of shape (T,) or (T, feats)
            Input time series to score. The same feature layout used during
            training is expected.

        Returns
        -------
        scores : np.ndarray of shape (T,)
            Point-wise anomaly scores. Larger values indicate higher deviation
            from the learned forecasting behavior.
        """
        test_loader = DataLoader(
            ForecastDataset(
                data, window_size=self.window_size, pred_len=self.pred_len
            ),
            batch_size=self.batch_size,
            shuffle=False,
        )

        self.model.eval()
        scores = []
        y_hats = []

        loop = tqdm.tqdm(
            enumerate(test_loader),
            total=len(test_loader),
            leave=True,
        )

        with torch.no_grad():
            for idx, (x, target) in loop:
                x, target = x.to(self.device), target.to(self.device)

                output = self.model(x)
                output = output.view(-1, self.feats * self.pred_len)
                target = target.view(-1, self.feats * self.pred_len)

                mse = torch.sub(output, target).pow(2)

                y_hats.append(output.cpu())
                scores.append(mse.cpu())
                loop.set_description("Testing:")

        # Concatenate all batches and average over feature dimension
        scores = torch.cat(scores, dim=0)      # (N_windows, feats * pred_len)
        scores = scores.numpy()
        scores = np.mean(scores, axis=1)       # (N_windows,)

        y_hats = torch.cat(y_hats, dim=0)
        y_hats = y_hats.numpy()
        l, w = y_hats.shape  # currently unused but kept for debugging

        assert scores.ndim == 1
        print("scores: ", scores.shape)

        # Map window-level scores back to full time series with padding
        if scores.shape[0] < len(data):
            padded_decision_scores_ = np.zeros(len(data))
            # First few points share the first window's score
            pad_front = self.window_size + self.pred_len - 1
            padded_decision_scores_[:pad_front] = scores[0]
            # Remaining positions aligned with sliding windows
            padded_decision_scores_[pad_front:] = scores

        self.__anomaly_score = padded_decision_scores_
        return padded_decision_scores_

    def anomaly_score(self) -> np.ndarray:
        """
        Return the last computed anomaly scores.

        Returns
        -------
        scores : np.ndarray
            Cached anomaly scores produced by the most recent call to
            ``decision_function``.
        """
        return self.__anomaly_score

    def get_y_hat(self) -> np.ndarray:
        """
        Return stored model predictions (if used).

        Notes
        -----
        Currently `y_hats` is never set inside `decision_function`
        (the assignment is commented out). You can enable it by assigning
        `self.y_hats = y_hats` after concatenation if you want to inspect
        raw forecasts.

        Returns
        -------
        y_hats : np.ndarray
            Cached predicted values, or ``None`` if not populated.
        """
        return self.y_hats

    def param_statistic(self, save_file: str) -> None:
        """
        Save a summary of the CNN model parameters to a text file.

        This uses `torchinfo.summary` to compute layer-wise parameter counts
        and tensor shapes for the underlying `CNNModel`.

        Parameters
        ----------
        save_file : str
            Path to the output file where the model summary will be written.
        """
        model_stats = torchinfo.summary(
            self.model,
            (self.batch_size, self.window_size),
            verbose=0,
        )
        with open(save_file, "w") as f:
            f.write(str(model_stats))