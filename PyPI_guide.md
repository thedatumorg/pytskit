# Release guide

A release is made on GitHub. The `publish` workflow then runs the tests, builds the wheel and uploads it to
PyPI. Nobody needs a PyPI token.

## Once: let PyPI trust the workflow

1. On pypi.org: **Your projects** → `pytskit` → **Manage** → **Publishing** → **Add a new publisher** →
   **GitHub**. Owner `thedatumorg`, repository `pytskit`, workflow `publish.yml`, environment `pypi`.
2. On GitHub: **Settings** → **Environments** → **New environment** `pypi`. Add yourself under
   **Required reviewers**, so that every upload waits for your approval.

## Every release

1. In a pull request, set `version` in `pyproject.toml` and add a section to `CHANGELOG.md`.
   A version can never be uploaded twice, not even after it is deleted from PyPI.
   - `0.1.0a1`, `0.1.0a2`: alpha versions
   - `0.1.0`: the first stable version, then `0.1.1` for fixes and `0.2.0` for new features
2. Merge the pull request.
3. On GitHub: **Releases** → **Draft a new release**.
   - **Choose a tag**: `v` and the version, for example `v0.1.0a2`, then **Create new tag** on `main`
   - Title: the same as the tag
   - Description: the section of `CHANGELOG.md`
   - Tick **Set as a pre-release** for alpha and beta versions
   - **Publish release**
4. In **Actions**, open the `publish` run and approve the deployment to `pypi`.
   The run stops before uploading if the tests fail or if the tag does not match `pyproject.toml`.
5. Check https://pypi.org/project/pytskit/ and install the new version in a fresh environment:

   ```bash
   pip install pytskit==<version>
   python -c "import pytskit; print(pytskit.__version__)"
   ```

## Build locally (optional)

To look at the wheel before a release:

```bash
python -m pip install -U build twine
rm -rf dist build *.egg-info
python -m build --wheel
python -m twine check dist/*
```
