import argparse
import json
import time as tm
import torch

from sklearn.preprocessing import LabelEncoder

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pytskit.classification.model_factory import build_model
from pytskit.transform.normalization import *
from pytskit.utils.helpers.tools import create_directory,compute_classification_metrics
from pytskit.utils.data.dataset_factory import create_numpy_dataset
from pytskit.utils.data.data_modules import TSDataModule


# parse arguments
parser = argparse.ArgumentParser()
parser.add_argument("-d", "--data", required=False, default="/data/datasets/Univariate_ts/")
parser.add_argument("-dl", "--deep_learning", action='store_true', help="Use deep learning model")
parser.add_argument("-p", "--problem", required=False, default="ArrowHead")  # see data_loader.regression_datasets
parser.add_argument("-c", "--classifier", required=False, default="1nn")  # see regressor_tools.all_models
parser.add_argument("-i", "--itr", required=False, default=1)
parser.add_argument("-n", "--norm", required=False, default="zscore")  # none, standard, minmax
parser.add_argument('-k','--config',required=False,default='benchmark/model_configs/classification/distance/euclidean_1NN.json') # model config files json
parser.add_argument('-s','--save_model',required=False,default=None)



def benchmark(
        #data_root="./data/Multivariate_ts/"
        data_root = './dummy_data/Univariate2018_ts',
        problem='BasicMotions',
        classifier_name='distance',
        itr=1,normalization='zscore',
        model_config=None,
        output_mode='a',
        save_model = './saved_models/'
    ):
    module = "ClassificationExperiment"
    data_path = data_root
    problem = problem
    classifier_name = classifier_name
    itr = itr
    normalization = normalization
    config = model_config
    save_model = save_model

    # create output directory
    output_directory = "results/classification/"
    if normalization != None:
        output_directory = "results/classification/"
    output_directory = output_directory + classifier_name + '/' + problem + '/itr_' + str(itr) + '/'
    create_directory(output_directory)

    print("=======================================================================")
    print("[{}] Starting Classification Experiment".format(module))
    print("=======================================================================")
    print("[{}] Data path: {}".format(module, data_path))
    print("[{}] Output Dir: {}".format(module, output_directory))
    print("[{}] Iteration: {}".format(module, itr))
    print("[{}] Problem: {}".format(module, problem))
    print("[{}] Classifier: {}".format(module, classifier_name))
    print("[{}] Normalisation: {}".format(module, normalization))

    #Call Datasets
    print("[{}] Loading data".format(module))
    X_train,y_train,X_test,y_test = create_numpy_dataset(name =problem,path=data_path)

    #Create Normalizer & Normalize Data
    print("[{}] X_train: {}".format(module, X_train.shape))
    print("[{}] X_test: {}".format(module, X_test.shape))
    normalizer, X_train_transform = create_normalizer(normalization,X_train)
    X_test_transform = normalizer.transform(X_test)

    #Normalize Labels
    label_encode = LabelEncoder()
    y_train_transformed = label_encode.fit_transform(y_train)
    y_test_transformed = label_encode.transform(y_test)

    #Build Model
    if config is not None:
        model_kwargs = json.load(open(config))

    model = build_model(name = classifier_name,model_kwargs=model_kwargs)


    fit_start = tm.time()
    #Fit Data
    model.fit(X_train_transform, y_train_transformed)
    fit_end = tm.time()

    #Predict
    pred_start = tm.time()
    model_pred = model.predict(X_test_transform)
    pred_end = tm.time()

    fit_time = fit_end - fit_start
    pred_time = pred_end-pred_start

    results = compute_classification_metrics(y_test_transformed,model_pred)
    model_params = pd.DataFrame([model_kwargs])
    model_params['normalization'] = normalization
    model_params['fit_time'] = fit_time
    model_params['pred_time'] = pred_time
    results = pd.concat([results,model_params],ignore_index=False,axis=1)

    print(results)
    filename = output_directory + 'classification_results.csv'
    with open(filename, 'a') as f:
        results.to_csv(f, mode=output_mode, header=f.tell()==0,index=False)


    if save_model is not None:
        save_name = problem + '/' + normalization
        model.save(path=save_model,name=save_name,X=X_test_transform)

    return results['acc'], results['precision'], results['recall'], results['f1'], fit_time, pred_time

def benchmark_dl(
        data_root="./data/Multivariate_ts/",
        problem='BasicMotions',
        classifier_name='mlp',
        itr=1,
        normalization='zscore',
        model_config=None,
        save_model=None
    ):

    data_path = data_root
    problem = problem
    classifier_name = classifier_name
    itr = itr
    normalization = normalization
    config = model_config
    save_model= save_model

    # create output directory
    output_directory = f"results/classification/{classifier_name}/"
    if normalization != None:
        output_directory = f"results/classification/{classifier_name}/"
    output_directory = output_directory + classifier_name + '/' + problem + '/itr_' + str(itr) + '/'
    create_directory(output_directory)

    print(torch.cuda.is_available())
    module = 'DLClassificationExperiment'

    print("=======================================================================")
    print("[{}] Starting Deep Learning Classification Experiment".format(module))
    print("=======================================================================")
    print("[{}] Data path: {}".format(module, data_path))
    print("[{}] Output Dir: {}".format(module, output_directory))
    print("[{}] Iteration: {}".format(module, itr))
    print("[{}] Problem: {}".format(module, problem))
    print("[{}] Classifier: {}".format(module, classifier_name))
    print("[{}] Normalisation: {}".format(module, normalization))

    #Call Datasets
    print("[{}] Loading data".format(module))
    X_train,y_train,X_test,y_test = create_numpy_dataset(name =problem,path=data_path)


    #Create Normalizer & Normalize Data
    print("[{}] X_train: {}".format(module, X_train.shape))
    print("[{}] X_test: {}".format(module, X_test.shape))
    normalizer, X_train_transform = create_normalizer(normalization,X_train)
    X_test_transform = normalizer.transform(X_test)

    #Normalize Labels
    label_encode = LabelEncoder()
    y_train_transformed = label_encode.fit_transform(y_train)
    y_test_transformed = label_encode.transform(y_test)

    #Call pytorch datamodule
    data_module = TSDataModule(problem,data_root,normalizer,label_encode)

    #Create loss function
    loss_fn = torch.nn.functional.cross_entropy

    #Add necessary params to model dict
    model_kwargs = None
    if config is not None:
        model_kwargs = json.load(open(config))

    if model_kwargs is None:
        model_kwargs = dict()
    
    model_kwargs['input_shape'] = X_train.shape
    model_kwargs['n_classes'] = len(label_encode.classes_)

    # debug class labels
    print("="* 80)
    print("[{}] Class labels: {}".format(module, label_encode.classes_))
    print("[{}] Number of classes: {}".format(module, model_kwargs['n_classes']))
    print("="* 80)

    model_kwargs['loss_fn'] = loss_fn
    if save_model is not None:
        time= pd.Timestamp.now().to_pydatetime()
        save_directory = save_model + problem + '/' + classifier_name + '_' + time.strftime('%d_%m_%Y_%H_%M') + '/'
        create_directory(save_directory)
        model_kwargs['save_directory'] = save_directory

    #Create Model
    model = build_model(name=classifier_name,model_kwargs=model_kwargs)
    fit_time = tm.time()
    model.fit(data_module)
    fit_time = tm.time() - fit_time

    pred_time = tm.time()
    model_pred = model.predict(data_module)
    pred_time = tm.time() - pred_time

    results = compute_classification_metrics(y_test_transformed,model_pred.numpy())
    print(results)
    model_params = pd.DataFrame([model_kwargs])
    model_params['normalization'] = normalization
    results= pd.concat([results,model_params],ignore_index=False,axis=1)

    print(results)
    filename = output_directory + 'classification_results.csv'
    with open(filename, 'a') as f:
        results.to_csv(f, mode='a', header=f.tell()==0,index=False)

    return results["acc"], fit_time, pred_time



if __name__ == '__main__':
    arguments = parser.parse_args()

    data_path = arguments.data
    problem = arguments.problem
    classifier_name = arguments.classifier
    itr = arguments.itr
    norm = arguments.norm
    config = arguments.config
    save_model = arguments.save_model
    deep_learning = arguments.deep_learning


    if deep_learning:
        benchmark_dl(data_path, problem, classifier_name, itr, norm, config, save_model=save_model)
    else:
        benchmark(data_path, problem, classifier_name, itr, norm, config, save_model=save_model)