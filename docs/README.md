# Building the documentation

Use Python 3.11 or 3.12 in an environment where `pytskit` is installed, because Sphinx imports
the package to read the docstrings.

```bash
# in the repository root
pip install -e .
pip install -r docs/doc_requirements.txt

cd docs
make clean html
```

Open `docs/_build/html/index.html` in a browser.

- `index.rst`, `_static/custom.css`: landing page and colours
- `user_guide/`: one tutorial per task
- `api/`: lists of models; the page of each model is generated from its docstring
- `_ext/pytskit_docs.py`: marks the models that need external code and lists them in
  `availability.rst`. Both come from `pytskit/_not_included.py`, so there is nothing to update here
  when a model is added back.
