import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset

from sklearn.preprocessing import LabelEncoder

from pytskit.utils.data.dataset_factory import create_numpy_dataset
from pytskit.utils.data.data_preprocessing import load_from_tsfile

def create_torch_dataset(name = 'ArrowHead',path='./data/UCRArchive_2018/',split='TRAIN',transform=None,target_transform = None):
    """
    Create PyTorch dataset from .ts files.
    
    Parameters
    ----------
    name : str
        The name of the dataset.
    path : str
        The path to the dataset directory.
    split : str
        The dataset split to use ('TRAIN' or 'TEST').
    transform : callable, optional
        A function/transform that takes in an input sample and returns a transformed version.
    target_transform : callable, optional
        A function/transform that takes in the target and transforms it.
    """
    dataset = UEADataset(name,path,split,transform,target_transform)
    return dataset

class UCRDataset(Dataset):
    """
    PyTorch Dataset for UCR time series data in .tsv format.
    Assumes the first column is the label and the rest are time series data.
    
    Parameters
    ----------
    name : str
        The name of the dataset.
    path : str
        The path to the dataset directory.
    split : str
        The dataset split to use ('TRAIN' or 'TEST').
    transform : callable, optional
        A function/transform that takes in an input sample and returns a transformed version.
    target_transform : callable, optional
        A function/transform that takes in the target and transforms it.
    """
    def __init__(self,name="ArrowHead",path="./data/UCRArchive_2018/",split="TRAIN",transform=None,target_transform = None):
        self.name = name
        self.path = path
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        

        self.df = pd.read_csv(path +'{}/{}_{}.tsv'.format(self.name, self.name,split), header = None,delimiter='\t')
        
        self.X = torch.from_numpy(self.df.values[:,1:])
        self.X = torch.unsqueeze(self.X,1)

        self.y = torch.from_numpy(self.df.values[:,0])


    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, index):
        x = self.X[index,:]
        y = self.y[index,:]

        if self.transform is not None:
            x = self.transform(x)
        
        if self.target_transform is not None:
            y = self.target_transform(y)

        return x, y

class UEADataset(Dataset):
    """
    PyTorch Dataset for UEA time series data in .ts format.
    
    Parameters
    ----------
    name : str
        The name of the dataset.
    path : str
        The path to the dataset directory.
    split : str
        The dataset split to use ('TRAIN' or 'TEST').
    transform : callable, optional
        A function/transform that takes in an input sample and returns a transformed version.
    target_transform : callable, optional
        A function/transform that takes in the target and transforms it.
    """

    def __init__(self,name='BasicMotions',path='../data/Multivariate_ts/',split='TRAIN',transform=None,target_transform=None):
        self.name = name
        self.path = path
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        dataset_path = path +'{}/{}_{}.ts'.format(self.name, self.name,split)
        X,y,meta_data = load_from_tsfile(dataset_path,return_meta_data=True)

        X_train,y_train,X_test,y_test = create_numpy_dataset(name =self.name,path=self.path)

        if split == 'TRAIN':
            X,y = X_train,y_train
        else:
            X,y = X_test,y_test

        if self.transform != None:
            X = self.transform.transform(X)
        if self.target_transform != None:
            y = self.target_transform.transform(y)

        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))
        

        self.meta_data = meta_data

    def __len__(self):
        return len(self.y)
    
    def __getitem__(self,index):
        x = self.X[index]
        y = self.y[index]

        return x, y
    
    def label_inverse_transform(self,y):
        return self.label_encoder.transform(y)

