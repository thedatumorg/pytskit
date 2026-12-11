"""
This function is adapted from [moment] by [mononitogoswami]
Original source: [https://github.com/moment-timeseries-foundation-model/moment]
"""

from pytskit.anomaly_detection.models.momentfm.moment import MOMENTPipeline
from pytskit.anomaly_detection.models.momentfm.moment_util import Masking
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch import nn
import math

from .base import BaseDetector
from ..utils.dataset import ReconstructDataset_Moment
from ..utils.torch_utility import EarlyStoppingTorch, get_gpu

class MOMENTAD(BaseDetector):
    """
    MOMENT-based time series anomaly detector.

    This detector wraps the pretrained **MOMENT-1-base** foundation model and
    uses reconstruction error as the anomaly score. It supports two usage modes:

    - **Zero-shot detection** via :meth:`zero_shot`: MOMENT is used as-is in
      reconstruction mode with no finetuning.
    - **Finetuned detection** via :meth:`fit` + :meth:`decision_function`:
      MOMENT is trained to reconstruct masked windows from the input series,
      and anomalies are identified where reconstruction error is high.

    Parameters
    ----------
    win_size : int, default=256
        Length of the sliding window used for MOMENT input (sequence length
        in timesteps).

    input_c : int, default=1
        Number of feature channels in the input time series. The underlying
        MOMENT model expects input of shape
        ``(batch_size, n_channels, win_size)``.

    batch_size : int, default=128
        Batch size for both training/finetuning and evaluation.

    epochs : int, default=2
        Number of finetuning epochs in :meth:`fit`.

    validation_size : float, default=0.1
        Fraction of the time series reserved for validation. Currently only
        used to create train/validation splits; the validation loop is
        commented out.

    lr : float, default=1e-4
        Learning rate for the Adam optimizer during finetuning.

    Attributes
    ----------
    model_name : str
        Name of the underlying model (``"MOMENT"``).

    win_size : int
        Sliding window length used in :class:`ReconstructDataset_Moment`.

    input_c : int
        Number of channels in the input data.

    batch_size : int
        Batch size for training and inference.

    epochs : int
        Number of training epochs used in :meth:`fit`.

    validation_size : float
        Proportion of data reserved for validation.

    lr : float
        Learning rate used by the optimizer.

    device : torch.device
        Device on which the model and tensors are placed (e.g., ``"cuda"``).

    model : MOMENTPipeline
        MOMENT pipeline loaded from the `"AutonLab/MOMENT-1-base"` checkpoint
        in reconstruction mode.

    criterion : nn.Module
        Mean squared error loss used during finetuning.

    anomaly_criterion : nn.Module
        Element-wise mean squared error used for anomaly scoring.

    optimizer : torch.optim.Optimizer
        Adam optimizer used to update MOMENT parameters during finetuning.

    scheduler : torch.optim.lr_scheduler._LRScheduler
        Step LR scheduler used to decay the learning rate over epochs.

    early_stopping : EarlyStoppingTorch
        Utility to stop training early based on validation loss (currently
        commented out).

    score_list : list[np.ndarray]
        Internal list of per-batch anomaly score arrays accumulated during
        zero-shot or finetuned evaluation.

    decision_scores_ : np.ndarray
        Final point-wise anomaly scores aligned to the original time series
        indices after zero-shot or finetuned evaluation.

    __anomaly_score : np.ndarray
        Cached anomaly scores used by :meth:`anomaly_score`.
    """
    def __init__(self, 
                 win_size=256, 
                 input_c=1, 
                 batch_size=128,
                 epochs=2,
                 validation_size=0.1,
                 lr=1e-4):

        self.model_name = 'MOMENT'
        self.win_size = win_size
        self.input_c = input_c
        self.batch_size = batch_size
        self.anomaly_criterion = nn.MSELoss(reduce=False)
        self.epochs = epochs
        self.validation_size = validation_size
        self.lr = lr

        cuda = True        
        self.cuda = cuda
        self.device = get_gpu(self.cuda)


        self.model = MOMENTPipeline.from_pretrained(
            "AutonLab/MOMENT-1-base", 
            model_kwargs={"task_name": "reconstruction"}, # For anomaly detection, we will load MOMENT in `reconstruction` mode
        )
        self.model.init()
        self.model = self.model.to("cuda").float()
        # Optimize Mean Squarred Error using your favourite optimizer
        self.criterion = torch.nn.MSELoss() 
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=5, gamma=0.75)
        self.save_path = None
        self.early_stopping = EarlyStoppingTorch(save_path=self.save_path, patience=3)

    def zero_shot(self, data):

        test_loader = DataLoader(
            dataset=ReconstructDataset_Moment(data, window_size=self.win_size),
            batch_size=self.batch_size,
            shuffle=False)

        trues, preds = [], []
        self.score_list = []
        with torch.no_grad():
            for batch_x, batch_masks in tqdm(test_loader, total=len(test_loader)):
                batch_x = batch_x.to("cuda").float()
                batch_masks = batch_masks.to("cuda")
                batch_x = batch_x.permute(0,2,1)

                # print('batch_x: ', batch_x.shape)             # [batch_size, n_channels, window_size]
                # print('batch_masks: ', batch_masks.shape)     # [batch_size, window_size]

                output = self.model(x_enc=batch_x, input_mask=batch_masks) # [batch_size, n_channels, window_size]
                score = torch.mean(self.anomaly_criterion(batch_x, output.reconstruction), dim=-1).detach().cpu().numpy()[:, -1]
                self.score_list.append(score)

        self.__anomaly_score = np.concatenate(self.score_list, axis=0).reshape(-1)

        if self.__anomaly_score.shape[0] < len(data):
            self.__anomaly_score = np.array([self.__anomaly_score[0]]*math.ceil((self.win_size-1)/2) + 
                        list(self.__anomaly_score) + [self.__anomaly_score[-1]]*((self.win_size-1)//2))
        self.decision_scores_ = self.__anomaly_score


    def fit(self, data):
        """
        Finetune MOMENT on the given time series using masked reconstruction.

        The procedure is:

        1. Split the series into training and validation segments using
           ``validation_size``.
        2. Wrap each segment using :class:`ReconstructDataset_Moment`, which
           returns sliding windows and their corresponding masks.
        3. For each batch in the training set:
           - Permute input to ``(B, C, L)`` and flatten across channels to
             shape ``(B * C, 1, L)`` for masking.
           - Generate a random patch-level mask using :class:`Masking` with
             a 30% mask ratio.
           - Run MOMENT in masked reconstruction mode.
           - Compute MSE loss between reconstructed windows and original
             windows, aggregated per-batch.
           - Backpropagate and update the model.
        4. (Optional) A validation loop and early stopping can be enabled
           by uncommenting the provided code.

        Parameters
        ----------
        data : np.ndarray of shape (T, input_c)
            Input multivariate time series used to finetune the MOMENT model.

        Returns
        -------
        self : MOMENTAD
            The finetuned detector instance.
        """
        tsTrain = data[:int((1-self.validation_size)*len(data))]
        tsValid = data[int((1-self.validation_size)*len(data)):]

        train_loader = DataLoader(
            dataset=ReconstructDataset_Moment(tsTrain, window_size=self.win_size),
            batch_size=self.batch_size,
            shuffle=True
        )
        
        valid_loader = DataLoader(
            dataset=ReconstructDataset_Moment(tsValid, window_size=self.win_size),
            batch_size=self.batch_size,
            shuffle=False
        )

        mask_generator = Masking(mask_ratio=0.3) # Mask 30% of patches randomly 


        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for batch_x, batch_masks in tqdm(train_loader, total=len(train_loader)):
                batch_x = batch_x.to(self.device).float()
                batch_x = batch_x.permute(0,2,1)
                # print('batch_x: ', batch_x.shape)

                original = batch_x
                n_channels = batch_x.shape[1]
                
                # Reshape to [batch_size * n_channels, 1, window_size]
                batch_x = batch_x.reshape((-1, 1, self.win_size)) 
                
                batch_masks = batch_masks.to(self.device).long()
                batch_masks = batch_masks.repeat_interleave(n_channels, axis=0)
                
                # Randomly mask some patches of data
                mask = mask_generator.generate_mask(
                    x=batch_x, input_mask=batch_masks).to(self.device).long()
                
                mask = torch.nn.functional.pad(mask, (0, batch_masks.size(1) - mask.size(1)), mode='constant', value=1)

                # Forward
                model_output = self.model(
                    x_enc=batch_x,
                    input_mask=batch_masks,
                    mask=mask,
                ).reconstruction
                model_output = torch.nn.functional.pad(model_output, (0, original.size(2)-model_output.size(2)), mode='replicate')

                output = model_output.reshape(original.size(0), n_channels, self.win_size)

                # Compute loss
                loss = self.criterion(output, original)
                    
                # print(f"loss: {loss.item()}")
                
                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            # self.model.eval()
            # avg_loss = 0
            # with torch.no_grad():
            #     for batch_x, batch_masks in tqdm(valid_loader, total=len(valid_loader)):
            #         batch_x = batch_x.to("cuda").float()
            #         batch_masks = batch_masks.to("cuda")
            #         batch_x = batch_x.permute(0,2,1)

            #         print('batch_x: ', batch_x.shape)
            #         print('batch_masks: ', batch_masks.shape)

            #         output = self.model(batch_x, input_mask=batch_masks) 

            #         loss = self.criterion(output.reconstruction.reshape(-1, n_channels, self.win_size), batch_x)
            #         print(f"loss: {loss.item()}")
            #         avg_loss += loss.cpu().item()

            # valid_loss = avg_loss/max(len(valid_loader), 1)
            # self.scheduler.step()
            # self.early_stopping(valid_loss, self.model)
            # if self.early_stopping.early_stop:
            #     print("   Early stopping<<<")
            #     break
        
    def decision_function(self, data):
        """
        Compute anomaly scores using the (optionally finetuned) MOMENT model.

        This method:

        1. Wraps the input series with :class:`ReconstructDataset_Moment`,
           producing sliding windows and masks.
        2. Runs MOMENT in reconstruction mode on each batch.
        3. Computes per-window reconstruction error (MSE) at the last
           timestep averaged over channels.
        4. Concatenates the window scores and pads them back to a point-wise
           score series aligned with the input.

        Parameters
        ----------
        data : np.ndarray of shape (T, input_c)
            Input multivariate time series to score using the current MOMENT
            parameters (either zero-shot or finetuned).

        Returns
        -------
        scores : np.ndarray of shape (T,)
            Point-wise anomaly scores, where higher values indicate more
            anomalous behavior.
        """

        test_loader = DataLoader(
            dataset=ReconstructDataset_Moment(data, window_size=self.win_size),
            batch_size=self.batch_size,
            shuffle=False)

        trues, preds = [], []
        self.score_list = []
        with torch.no_grad():
            for batch_x, batch_masks in tqdm(test_loader, total=len(test_loader)):
                batch_x = batch_x.to("cuda").float()
                batch_masks = batch_masks.to("cuda")
                batch_x = batch_x.permute(0,2,1)

                # print('batch_x: ', batch_x.shape)             # [batch_size, n_channels, window_size]
                # print('batch_masks: ', batch_masks.shape)     # [batch_size, window_size]
                output = self.model(x_enc=batch_x, input_mask=batch_masks)
                score = torch.mean(self.anomaly_criterion(batch_x, output.reconstruction), dim=-1).detach().cpu().numpy()[:, -1]
                self.score_list.append(score)

        self.__anomaly_score = np.concatenate(self.score_list, axis=0).reshape(-1)

        if self.__anomaly_score.shape[0] < len(data):
            self.__anomaly_score = np.array([self.__anomaly_score[0]]*math.ceil((self.win_size-1)/2) + 
                        list(self.__anomaly_score) + [self.__anomaly_score[-1]]*((self.win_size-1)//2))

        return self.__anomaly_score