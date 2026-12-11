# Forecasting datasets

pytskit does not ship datasets. Put them here, one folder per dataset:

- `TSB-Forecasting-U/<dataset>/`: univariate series
- `TSB-Forecasting-M/<dataset>/`: multivariate series

Each folder holds one CSV file per series, with the columns `date`, `data` and `cols` (the name of the
variable). The names and settings of the datasets are in `benchmark/model_configs/forecasting/dataset_config.json`.

To download example datasets (ETTh1 and ETTh2) from their original source:

```bash
python benchmark/download_data.py
```

Please check the licence of each dataset before you use it.
