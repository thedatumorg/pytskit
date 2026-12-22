<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pytskit-overview-dark.png">
  <img src="assets/pytskit-overview.png" width="860" alt="pytskit, a comprehensive time series toolkit. 272 algorithms: classification 55, clustering 33, anomaly detection 39, forecasting 93, distance measures 52. Plus 24 transforms.">
</picture>
</p>

<p align="center">
<a href="https://thedatumorg.github.io/pytskit/"><img src="https://img.shields.io/badge/docs-online-informational" alt="Documentation"></a>
<a href="https://pypi.org/project/pytskit/"><img src="https://img.shields.io/pypi/v/pytskit?include_prereleases&label=PyPI" alt="PyPI version"></a>
<img src="https://img.shields.io/badge/python-3.10%20--%203.12-blue" alt="Python 3.10 to 3.12">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green" alt="Apache License 2.0"></a>
</p>

<p align="center">
<b><a href="https://thedatumorg.github.io/pytskit/">Documentation</a></b> ·
<a href="https://thedatumorg.github.io/pytskit/user_guide/index.html">User guide</a> ·
<a href="https://thedatumorg.github.io/pytskit/api/index.html">API reference</a> ·
<a href="https://pypi.org/project/pytskit/">PyPI</a> ·
<a href="CHANGELOG.md">Changelog</a>
</p>

`pytskit` is a Python library for time series analysis. It covers **six core tasks**: classification, clustering, anomaly detection, forecasting, transformation and distance measurement. Its **272** algorithms range from classical statistics to deep networks and foundation models, all behind one scikit-learn style API. Practitioners can try many models with the same few lines of code, and researchers can compare them under the same conditions.

- **Breadth and depth**: statistical, machine learning, deep learning and foundation models, plus 24 transforms
- **scikit-learn style**: the familiar `fit` / `predict` interface
- **Built for benchmarking**: scripts, model configs and metrics for fair comparisons on public and custom datasets
- **One install**: all modules share one environment, built on scikit-learn and PyTorch

**This is an early alpha release.** Interfaces may still change.

## Installation

Python 3.10, 3.11 or 3.12 is required. `pytskit` installs on Linux (x86_64 and ARM64), macOS on Apple Silicon and Windows. Intel Macs are not supported, because PyTorch no longer publishes packages for them. We recommend a fresh environment, because `pytskit` pins the versions of PyTorch, transformers and other packages; a full install takes about 8 GB.

```bash
conda create -n pytskit python=3.11 -y
conda activate pytskit
pip install pytskit
```

To change the code or run the scripts in [benchmark/](benchmark), install from source instead:

```bash
git clone https://github.com/thedatumorg/pytskit.git
cd pytskit
pip install -e .
```

Some methods need an extra package that `pytskit` does not install:

| Methods | Command |
|---|---|
| `MrSQM` | `pip install mrsqm` (GPL-3.0) |
| `MrSEQL` | `pip install mrseql` |
| Catch22 (transformation, classifier and `catch22-i` distance), FreshPRINCE, CIF, DrCIF | `pip install "pycatch22>=0.4.5,<0.6"` (GPL-3.0, may need a C compiler) |

## Quick start

Anomaly detection:

```python
import numpy as np
from pytskit.anomaly_detection import IForest
from pytskit.utils import find_length_rank

X = np.random.randn(500, 3)  # (time series length, number of channels)
clf = IForest(slidingWindow=find_length_rank(X, rank=1), sub=False)
clf.fit(X)
print(clf.decision_function(X).shape)  # (500,)
```

Classification:

```python
import numpy as np
from pytskit.classification import SupportVectorClassifier

X = np.random.randn(4, 3, 10)  # (number of series, number of channels, length)
y = np.array(["low", "low", "high", "high"])
clf = SupportVectorClassifier(C=1, class_weight="balanced")
clf.fit(X, y)
print(clf.predict(np.random.randn(3, 3, 10)))
```

Distance:

```python
import numpy as np
from pytskit.distance import dtw_d_measure

X, Y = np.random.randn(10, 2, 50), np.random.randn(5, 2, 50)
print(dtw_d_measure(X, Y).shape)  # (10, 5)
```

## Documentation

The [documentation](https://thedatumorg.github.io/pytskit/) has an installation guide, a tutorial per task, the API reference and the list of available models. Its source is in [docs/](docs), and [docs/README.md](docs/README.md) explains how to build it locally. Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

Each module also has a short page with a usage example and its benchmark commands:
[classification](pytskit/classification/pytskit-CLS.md),
[clustering](pytskit/clustering/pytskit-CLU.md),
[anomaly detection](pytskit/anomaly_detection/pytskit-AD.md),
[forecasting](pytskit/forecasting/pytskit-Forecasting.md),
[distance](pytskit/distance/pytskit-Distance.md).

## License

`pytskit` is released under the [Apache License 2.0](LICENSE). Code adapted from other projects keeps its own licence, listed in [LICENSE_THIRD_PARTY.md](LICENSE_THIRD_PARTY.md).

A few models need code that `pytskit` does not ship, because the original licence does not allow it or has not been confirmed yet. Using one raises `ModelNotIncludedError`, whose message points to the original work. The [documentation](https://thedatumorg.github.io/pytskit/availability.html) marks these models.

## Meet The Team

<p>
<a href="https://github.com/johnpaparrizos"><img src="https://github.com/johnpaparrizos.png?size=120" width="60" height="60" alt="johnpaparrizos" title="johnpaparrizos"></a>
<a href="https://github.com/Ivan-Fan"><img src="https://github.com/Ivan-Fan.png?size=120" width="60" height="60" alt="Ivan-Fan" title="Ivan-Fan"></a>
<a href="https://github.com/Yusen-Peng"><img src="https://github.com/Yusen-Peng.png?size=120" width="60" height="60" alt="Yusen-Peng" title="Yusen-Peng"></a>
<a href="https://github.com/tomaszfrelek2"><img src="https://github.com/tomaszfrelek2.png?size=120" width="60" height="60" alt="tomaszfrelek2" title="tomaszfrelek2"></a>
<a href="https://github.com/lifrank1"><img src="https://github.com/lifrank1.png?size=120" width="60" height="60" alt="lifrank1" title="lifrank1"></a>
<a href="https://github.com/wocqcm2"><img src="https://github.com/wocqcm2.png?size=120" width="60" height="60" alt="wocqcm2" title="wocqcm2"></a>
<a href="https://github.com/mkikta"><img src="https://github.com/mkikta.png?size=120" width="60" height="60" alt="mkikta" title="mkikta"></a>
</p>

Core developers:

- Dr. John Paparrizos (paparrizos.1@osu.edu)
- Fan Yang
- Yusen Peng
- Tomasz Frelek
- Frank Li
- Qiao Xiao
- Mark Kikta

## Citation

Please cite our work if you find it useful/helpful:

```bibtex
@misc{pytskit2026,
      title={pytskit: A Comprehensive Time Series Toolkit}, 
      author={{pytskit contributors at the DATUM Lab}},
      year={2026}
}
```

## Affiliations

pytskit is developed by researchers at:

<p align="center">
<a href="https://www.osu.edu/"><img src="assets/Ohio_State_University_seal_logo.svg" width="110" alt="The Ohio State University"></a>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<a href="https://www.auth.gr/en/"><img src="assets/AUTH_banner_logo.webp" width="300" alt="Aristotle University of Thessaloniki"></a>
</p>
