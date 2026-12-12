# pytskit

`pytskit` is a Python toolkit for time series analysis. It covers six core tasks behind one scikit-learn style API: classification, clustering, anomaly detection, forecasting, transformation and distance measurement. Its 272 algorithms range from classical statistics to deep networks and foundation models.

[Documentation](https://thedatumorg.github.io/pytskit/) · [Source code](https://github.com/thedatumorg/pytskit) · [Changelog](https://github.com/thedatumorg/pytskit/blob/main/CHANGELOG.md)

**This is an early alpha release.** Interfaces may still change.

## Installation

Python 3.10, 3.11 or 3.12 is required. `pytskit` installs on Linux (x86_64 and ARM64), macOS on Apple Silicon and Windows. Intel Macs are not supported, because PyTorch no longer publishes packages for them. We recommend a fresh environment, because `pytskit` pins the versions of PyTorch, transformers and other packages; a full install takes about 8 GB.

```bash
pip install pytskit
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

More examples, a tutorial for each task and the full list of models are in the [documentation](https://thedatumorg.github.io/pytskit/).

## License

`pytskit` is released under the Apache License 2.0. Code adapted from other projects keeps its own licence. The licence texts are installed with the package, in `LICENSE` and `LICENSE_THIRD_PARTY.md`.

A few models need code that `pytskit` does not ship, because the original licence does not allow it or has not been confirmed yet. Using one raises `ModelNotIncludedError`, whose message points to the original work. The [documentation](https://thedatumorg.github.io/pytskit/availability.html) marks these models.
