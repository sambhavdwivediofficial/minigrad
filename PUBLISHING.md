# Publishing MiniGrad to PyPI

This project has already been verified to build correctly (`pyproject.toml`, `LICENSE`, and `MANIFEST.in` are all in place, and both the wheel and the source distribution build and install cleanly). The steps below are what's left to actually publish it — all of which need your own PyPI account, so they have to run on your machine, not here.

## 1. One-time setup

1. Fill in the placeholders in `pyproject.toml` (`authors`, the `your-username` GitHub URLs under `[project.urls]`) and in `LICENSE` (copyright name/year).
2. Create a PyPI account at https://pypi.org/account/register/ (and, to test safely first, a separate account at https://test.pypi.org/account/register/).
3. Create an API token: PyPI account settings -> "API tokens" -> "Add API token". Save it somewhere safe — PyPI only shows it once.
4. Install the publishing tools:
   ```powershell
   python -m pip install build twine
   ```

## 2. Build the distributions

From the project root:
```powershell
python -m build
```
This creates `dist/minigrad_framework-0.3.0-py3-none-any.whl` and `dist/minigrad-framework-0.3.0.tar.gz`.

## 3. (Recommended) Upload to TestPyPI first

```powershell
python -m twine upload --repository testpypi dist/*
```
It will ask for a username (`__token__`) and password (the API token from TestPyPI, starting with `pypi-`). Then verify it installs correctly from there:
```powershell
python -m pip install --index-url https://test.pypi.org/simple/ minigrad-framework
```

## 4. Upload to the real PyPI

```powershell
python -m twine upload dist/*
```
Same prompts, using your real PyPI token this time. Once this finishes, anyone can run:
```powershell
pip install minigrad-framework
```

## 5. Releasing a new version later

Bump `version` in `pyproject.toml` (PyPI rejects re-uploading an existing version number), rebuild (`python -m build`), and upload again. There is no way to overwrite or delete a published version on PyPI — only release a new one.

## What NOT to publish

`artifacts/` (trained checkpoints, generated CSVs) and anything in `.gitignore` should never end up in the published package — `MANIFEST.in` already excludes `artifacts/` from the source distribution, and the wheel only ever contains the `minigrad/` package itself (see `[tool.setuptools.packages.find]` in `pyproject.toml`), not `tests/`, `examples/`, or `docs/`.
