import lightning as L
from pytskit.utils.data.dataset import create_torch_dataset

import torch
from torch.utils.data import DataLoader,random_split


'''
Time Series Data Module for managing training with PytorchLightning

Data Format:

(N,C,T)

N: Number of samples
C: Number of channels (univariate = 1, multivariate > 1)
T: Number of timepoints

'''

class TSDataModule(L.LightningDataModule):
    """
    Time Series Data Module for managing training with PytorchLightning.

    Parameters
    ----------
    name : str
        The name of the dataset.
    data_dir : str
        The directory where the dataset is stored.
    transform : callable, optional
        A function/transform that takes in an input sample and returns a transformed version.
    target_transform : callable, optional
        A function/transform that takes in the target and transforms it.
    batch_size : int, optional
        The batch size for the dataloaders. Default is 32.
    """
    def __init__(
            self, 
            name='BasicMotions',
            data_dir = "../data/Multivariate_ts",
            transform=None,
            target_transform=None,
            batch_size=32):
        super().__init__()
        self.data_dir = data_dir
        self.name = name
        self.transform = transform
        self.target_transform = target_transform
        self.batch_size = batch_size

    def prepare_data(self):
        # download
        pass

    def setup(self, stage: str):
        """
        Set up datasets for different stages.
        
        Parameters
        ----------
        stage : str
            The stage to set up. One of 'fit', 'test', or 'predict'.
        """
        # Assign train/val datasets for use in dataloaders
        if stage == "fit":
            ts_full = create_torch_dataset(self.name,self.data_dir,'TRAIN',self.transform,self.target_transform)
            
            ts_len = len(ts_full)
            val_size = int(ts_len / 5)

            self.ts_train, self.ts_val = random_split(
                ts_full, [ts_len-val_size,val_size], generator=torch.Generator().manual_seed(42)
            )

            self.ts_train = ts_full

        # Assign test dataset for use in dataloader(s)
        if stage == "test":
            self.ts_test = create_torch_dataset(self.name,self.data_dir,'TEST',self.transform,self.target_transform)

        if stage == "predict":
            self.ts_predict = create_torch_dataset(self.name,self.data_dir,'TEST',self.transform,self.target_transform)

    def train_dataloader(self):
        """
        Return the training dataloader.

        Returns
        -------
        DataLoader
            The training dataloader.
        """
        return DataLoader(self.ts_train, batch_size=self.batch_size)

    def val_dataloader(self):
        """
        Return the validation dataloader.
        
        Returns
        -------
        DataLoader
            The validation dataloader.
        """
        return DataLoader(self.ts_val, batch_size=self.batch_size)

    def test_dataloader(self):
        """
        Return the test dataloader.

        Returns
        -------
        DataLoader
            The test dataloader.
        """
        return DataLoader(self.ts_test, batch_size=self.batch_size)

    def predict_dataloader(self):
        """
        Return the predict dataloader.

        Returns
        -------
        DataLoader
            The predict dataloader.
        """
        return DataLoader(self.ts_predict, batch_size=self.batch_size,shuffle=False,num_workers=32)