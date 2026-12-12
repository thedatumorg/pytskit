Installation
============

pytskit needs Python 3.10, 3.11 or 3.12. It installs on Linux (x86_64 and ARM64), macOS on Apple
Silicon and Windows. Intel Macs are not supported, because PyTorch no longer publishes packages for
them. It pins the versions of PyTorch, transformers and other
packages, so we recommend a fresh environment. A full install takes about 8 GB.

.. code-block:: bash

   conda create -n pytskit python=3.11 -y
   conda activate pytskit
   pip install pytskit

Check that it works:

.. code-block:: bash

   python -c "import pytskit; print(pytskit.__version__)"

A few methods need an extra package, see :doc:`availability`.

Install from source
-------------------

Use this to change the code or to run the scripts in ``benchmark/``, which are not part of the
package on PyPI.

.. code-block:: bash

   git clone https://github.com/thedatumorg/pytskit.git
   cd pytskit
   pip install -e .

GPU support
-----------

Deep learning and foundation models use a CUDA GPU when PyTorch finds one:

.. code-block:: bash

   python -c "import torch; print(torch.cuda.is_available())"

Foundation models download their weights from Hugging Face the first time they are used.
