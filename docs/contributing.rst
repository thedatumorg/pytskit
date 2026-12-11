Contributing
============

Thanks for your interest in contributing to **pytskit**! We welcome contributions ranging from bug fixes and documentation improvements to new models, benchmarks, and research-grade extensions. This guide explains how to get started and how to contribute effectively.

Ways to Contribute
------------------

You can contribute in many ways, including:

* Fixing bugs
* Improving documentation or code examples
* Adding new algorithms (classification, clustering, anomaly detection, forecasting, distance measures)
* Adding benchmarks, datasets, or evaluation metrics

Getting Started
---------------

Fork and Clone
~~~~~~~~~~~~~~

1. Fork the repository on GitHub
2. Clone your fork locally:

.. code-block:: bash

   git clone https://github.com/<your-username>/pytskit.git
   cd pytskit

3. Add the upstream remote:

.. code-block:: bash

   git remote add upstream https://github.com/thedatumorg/pytskit.git


Set Up the Environment
~~~~~~~~~~~~~~~~~~~~~~

We recommend using **conda**.

.. code-block:: bash
    
    conda create -n pytskit python=3.11 -y
    conda activate pytskit
    python -m pip install -e .



Development Workflow
--------------------

Project Structure
~~~~~~~~~~~~~~~~~

Typical modules include:

* ``pytskit/classification/``
* ``pytskit/clustering/``
* ``pytskit/forecasting/``
* ``pytskit/anomaly_detection/``
* ``pytskit/distance/``
* ``pytskit/transform/``
* ``benchmark/``
* ``tests/``

New methods should follow existing abstractions (e.g., ``BaseClassifier``, ``DeepLearningClassifier``, etc.). If you're adding a new paradigm, document the design choice.


Branching
~~~~~~~~~

Create a new branch for each contribution:

.. code-block:: bash

   git checkout -b feature/my-awesome-change

We kindly ask you to keep branches well focused: one feature or fix per PR.

Coding Style
~~~~~~~~~~~~

* Use clear, descriptive variable and function names
* Emphasize readability and reproducibility
* Type hints are encouraged where practical


Adding New Models
-----------------

When adding a new algorithm or model:

* Use the existing factory pattern if applicable
* Ensure consistent input/output formats
* Add default hyperparameters
* Clearly document assumptions and limitations
* Include references to the original paper, if applicable
* If the code is adapted from another project, say which one, and check that its licence is compatible with Apache-2.0

Benchmarks and Experiments
--------------------------

Benchmarks should be:

* Reproducible
* Fair (same splits, same preprocessing)
* Explicit about randomness (set seeds)
* Logged clearly (accuracy, F1, runtime, memory if relevant)

If adding a new benchmark script:

* Reuse existing benchmark utilities where possible
* Avoid silent defaults
* Print and/or save results in a structured format


Documentation
-------------

Docs are written in **reStructuredText (.rst)**.

When contributing docs:

* Keep explanations concise
* Use code blocks liberally
* If you add a new feature, update the docs accordingly.


Tests
-----

The tests use small synthetic data and take about a minute. They also run on GitHub for every pull
request.

.. code-block:: bash

   pip install pytest
   python -m pytest tests

Please add a test when you fix a bug or add a model.


Commit Messages
---------------

Write meaningful commit messages:

* Good: ``Add DTW-based distance benchmark``
* Bad: ``fix stuff``

Keep commits clean and atomic.


Pull Requests
-------------

Before opening a PR:

* Rebase onto ``main`` if needed
* Run relevant benchmarks/tests
* Make sure code runs without errors

In your PR description, include:

* What the change does
* Why it's needed
* Any relevant issues it addresses
* Notes on performance or breaking changes (if any)

Draft PRs are totally fine for early feedback.
