import numpy as np
import pandas as pd

from pytskit.utils.data.data_preprocessing import load_from_tsfile
from pytskit.utils.helpers.tools import resample_length,fill_nontrailing_missing
from pytskit.utils.helpers.tsc_data_lists import univariate,multivariate

def create_numpy_dataset(name = 'ArrowHead',path= '../../dummy_data/Univariate2018_ts/' , return_meta_data =False,equalize_length=True,fill_missing = True):
    """
    Create numpy dataset from .ts files.
    
    Parameters
    ----------
    name : str
        The name of the dataset.
    path : str
        The path to the dataset directory.
    return_meta_data : bool, optional
        Whether to return metadata about the dataset. Default is False.
    equalize_length : bool, optional
        Whether to equalize the length of time series in the dataset. Default is True.
    fill_missing : bool, optional
        Whether to fill missing values in the dataset. Default is True.
    """
    
    train_dataset_path = path +'{}/{}_{}.ts'.format(name, name,'TRAIN')
    X_train,y_train,train_meta_data = load_from_tsfile(train_dataset_path,return_meta_data=True)

    test_dataset_path = path +'{}/{}_{}.ts'.format(name, name,'TEST')
    X_test,y_test,test_meta_data = load_from_tsfile(test_dataset_path,return_meta_data=True)
        
    if (not (train_meta_data['equallength'] and test_meta_data['equallength'])) and equalize_length:
        max_len = max([X_train.shape[2],X_test.shape[2]])

        extend_tmp = []
        if(X_train.shape[2] < X_test.shape[2]):
            X_train = np.pad(X_train, [(0,0),(0,0),(0,max_len - X_train.shape[2])],mode = 'constant',constant_values=np.nan)
        elif(X_train.shape[2] > X_test.shape[2]):
            X_test = np.pad(X_test, [(0,0),(0,0),(0,max_len - X_test.shape[2])],mode = 'constant',constant_values=np.nan)

        X_train = resample_length(X_train,max_len)
        X_test = resample_length(X_test,max_len)
    if (train_meta_data['missing'] or test_meta_data['missing']) and fill_missing:
        X_train = fill_nontrailing_missing(X_train)

        X_test = fill_nontrailing_missing(X_test)

    
    return X_train,y_train,X_test,y_test   


