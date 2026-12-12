# Changelog

All notable changes to `pytskit` are listed here. Versions follow [PEP 440](https://peps.python.org/pep-0440/):
`0.1.0a2` is the second alpha version of `0.1.0`.

## 0.1.0a3

### Fixed

- `pip install pytskit` failed on macOS, Windows and Linux on ARM, because `triton==3.0.0` was a dependency
  and only exists for Linux on x86_64. `triton` is no longer listed: PyTorch installs it where it is available.

### Added

- The tests also run on macOS and Windows.
- The installation guide lists the supported platforms. Intel Macs are not supported, because PyTorch no
  longer publishes packages for them.

## 0.1.0a2

### Fixed

- `SCINetForecaster` used the Crossformer network since 0.1.0a1. It now uses SCINet. Results obtained with
  `SCINetForecaster` in 0.1.0a1 are Crossformer results.
- `predict()` of every forecaster returns values in the original scale of the data. Before, deep learning,
  foundation and machine learning forecasters returned normalized values unless `inverse=True`.
- When a forecaster is fitted on several series, each series is normalized with its own statistics. Before,
  the statistics of the last series were used for all of them.
- `rolling_predict()` uses the normalization of `fit()` when `norm` is not given. `fit()` returns the model,
  so that `model.fit(data).predict(data)` works.
- Machine learning forecasters fitted with `norm=True` failed in `predict()`.
- Several docstrings were corrected (RecurrencePlot, Catch22, spectral transforms, IForest, RobustPCA, POLY,
  SAND, MatrixProfile, FreshPRINCE, WEASEL, Reformer).

### Changed

- Models whose code cannot be shipped for licensing reasons are described as needing external code. The error
  message says why and links to the original work.
- `rolling_predict()` still returns normalized values by default, so benchmark results do not change.

### Removed

- The example datasets are no longer stored in the repository. `benchmark/download_data.py` downloads ETTh1 and
  ETTh2 from their original source.
- Unused modules, files that could not be imported and leftover output files (about 70,000 lines).
- Benchmark configs of models that have no implementation.

### Added

- Documentation website, with a tutorial for each task and the API reference: https://thedatumorg.github.io/pytskit/
- Tests that run on every pull request, for Python 3.10, 3.11 and 3.12.

## 0.1.0a1

First alpha release on PyPI.
