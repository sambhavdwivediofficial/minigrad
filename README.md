# MiniGrad: Deep Learning Framework

MiniGrad is an educational, NumPy-backed neural-network framework. It implements a small dynamic computation graph, reverse-mode automatic differentiation, neural-network layers, SGD/Adam optimizers, binary cross-entropy with logits, and model-parameter checkpoints.

**Scope:** this is a CPU-only learning project, not a replacement for PyTorch, TensorFlow, or JAX. Tensors use `float64`; matrix multiplication currently supports 2-D arrays only; many production features are intentionally omitted.

## Documentation

| Document | What's in it |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | How the autograd engine, `Module` system, and `Trainer` actually work internally |
| [`docs/api.md`](docs/api.md) | Full reference for every public class and function in the package |
| [`docs/examples.md`](docs/examples.md) | Every script in `examples/`, the command to run it, and its actual output (including the result images) |
| [`LIMITATIONS.md`](LIMITATIONS.md) | What this project intentionally does not do, and why |
| [`PUBLISHING.md`](PUBLISHING.md) | How to build and publish this package to PyPI |

## What this project teaches

- How a tensor stores values and gradients.
- How forward operations create a computation graph.
- How the chain rule is applied in reverse mode.
- How trainable parameters are updated by optimizers.
- How an MLP can be trained without PyTorch or TensorFlow.
- How to validate gradient code with unit tests.

## Requirements

- Python 3.10+
- NumPy
- pytest (development only)

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Run tests

```bash
pytest -q
```
The tests cover core gradients, additional autodifferentiation operations, and checkpoint save/load behavior.

## Train

```powershell
python .\examples\train_xor.py
```

Training uses separate training, validation, and test datasets. It tracks validation loss, saves the best checkpoint, uses early stopping, and reports test metrics. The default checkpoint is `artifacts/xor_model.npz`.

Training options can be changed from the command line:

```powershell
python .\examples\train_xor.py --epochs 1500 --lr 0.02 --patience 150 --seed 12
python .\examples\train_xor.py --checkpoint artifacts\custom_xor.npz
```

## Predict one input pair

Run these commands after training:

```powershell
python .\examples\predict_xor.py 0.8 0.4
python .\examples\predict_xor.py -0.8 0.4
python .\examples\predict_xor.py 0.8 -0.4 --checkpoint artifacts\custom_xor.npz
```

The prediction command prints the estimated probability of class 1 and the predicted class. Same-sign input values are class 1; opposite-sign values are class 0.

## Evaluate a saved model

```powershell
python .\examples\evaluate_xor.py
python .\examples\evaluate_xor.py --samples 5000 --seed 42
python .\examples\evaluate_xor.py --threshold 0.6
python .\examples\evaluate_xor.py --checkpoint artifacts\custom_xor.npz
```

The evaluation command generates a new synthetic dataset and reports loss, accuracy, precision, recall, specificity, F1 score, and a confusion matrix. This is a synthetic XOR task, not evidence of performance on real-world data.

The script trains a small multilayer perceptron on a synthetic XOR-style classification task and writes model parameters to `artifacts/xor_model.npz`.

## Regression, classification, and tabular examples

```powershell
python -m pip install -e ".[dev,viz]"

python .\examples\regression_demo.py
python .\examples\regression_demo.py --plot artifacts\regression_loss.png

python .\examples\moons_spiral_classification.py --plot
python .\examples\moons_spiral_classification.py --task moons --plot
python .\examples\moons_spiral_classification.py --task spiral --spiral-classes 4 --plot

python .\examples\tabular_csv_demo.py
```

`regression_demo.py` fits a noisy nonlinear curve with Huber loss and reports R^2. `moons_spiral_classification.py` builds synthetic two-moons (binary) and spiral (multiclass) datasets, trains with the reusable `Trainer`, and with `--plot` saves a decision-boundary PNG under `artifacts/`. `tabular_csv_demo.py` synthesizes a small housing-price CSV, loads it with `CSVDataset`, standardizes it, and trains a `Linear + BatchNorm1d + ReLU` regressor with `AdamW`.

All three share the same reusable pieces now used across the project: `minigrad.data.{TensorDataset, CSVDataset, DataLoader}` for batching and `minigrad.engine.{Trainer, EarlyStopping}` for the train/validate/early-stop loop, instead of each script hand-rolling its own.

## What's new since v0.1.0

- **Tensor engine:** `reshape`, `transpose`/`.T`, axis-aware `sum`/`mean`, `max`/`argmax`, `exp`, `log`, `abs`, NumPy-style indexing (`__getitem__`), `log_softmax`/`softmax`, plus graph-level `where`/`concatenate`/`stack`.
- **Modules:** parameter/buffer separation, recursive `.train()`/`.eval()`, `Dropout`, `LayerNorm`, `BatchNorm1d`, `Flatten`.
- **Losses:** `mae_loss`, `huber_loss`, `softmax_cross_entropy`, `kl_divergence`.
- **Optimizers:** `RMSProp`, `AdamW` (decoupled weight decay), `clip_grad_norm_`, `StepLR`, `CosineAnnealingLR`, `LinearWarmupLR`.
- **Data/training:** `Dataset`/`TensorDataset`/`CSVDataset`/`DataLoader`, and a reusable `Trainer` + `EarlyStopping` (see `minigrad/engine.py`) that every example now shares.
- **Testing:** `gradcheck_multi` for multi-tensor ops, and a much larger test suite — shared-graph gradients, broadcasting sweeps, and a gradient check for every new op. See `LIMITATIONS.md` for what is intentionally still out of scope.

## CNNs, RNNs, and attention

- **Convolutional:** `Conv2d`, `MaxPool2d`, `AvgPool2d`, `pad2d` — every one of them composed from already-tested `Tensor` ops (slicing, `reshape`, `stack`, 2-D `matmul`), with no convolution-specific backward code. See `docs/architecture.md`.
- **Recurrent:** `RNNCell`/`LSTMCell`/`GRUCell` plus `RNN`/`LSTM`/`GRU` sequence wrappers — real backpropagation-through-time, via a plain Python loop over timesteps.
- **Attention:** `scaled_dot_product_attention`, `MultiHeadSelfAttention`, `FeedForward`, `TransformerEncoderBlock`, and a minimal causal `TransformerLM`, plus `sinusoidal_positional_encoding`.
- **New examples:** `examples/cnn_shapes_classification.py` (image classification) and `examples/char_lstm_demo.py` (a trainable, text-generating character-level language model). See `docs/examples.md`.
- **New module:** `Embedding`, for anywhere you need a trainable lookup table (used by both the recurrent and attention layers).

## Batched matmul, second-order autodiff, and resumable training

```powershell
python .\examples\predict_regression.py 1.5
python .\examples\predict_moons.py 1.0 0.5
python .\examples\predict_spiral.py 0.3 0.2
python .\examples\predict_tabular.py 3 1800 15 5.0
python .\examples\predict_cnn_shapes.py --true-class circle

python .\examples\char_transformer_demo.py
python .\examples\resume_training_demo.py
```

- **True batched matmul:** `@` now supports any number of broadcasting leading batch dimensions (not just plain 2-D), the same way `np.matmul` does. `MultiHeadSelfAttention` no longer loops over `(batch, head)` pairs in Python — it is one batched matmul — and `Linear` now accepts input of any rank (`[batch, features]` or `[batch, seq, features]`) with no code changes, since a 2-D weight matrix broadcasts against a higher-rank input automatically. See `docs/architecture.md`.
- **Second-order autodiff:** `Tensor.backward(create_graph=True)` makes `.grad` a differentiable `Tensor`, so a second `.backward()` call differentiates through the first. `minigrad.grad`, `minigrad.hvp`, `minigrad.hessian`, and `minigrad.newton_step` wrap this in a small functional API — `newton_step` reaches the exact minimum of a quadratic in one step, which only happens if the computed Hessian is exactly right. This is now supported through every op in the project with no remaining restriction (see the "Vectorized convolutions" section below for how the last gaps closed), and `hvp`/`hessian`/`newton_step` now also accept a list of `Tensor`s of any shapes — e.g. `hessian(fn, list(model.parameters()))` — instead of requiring one hand-flattened 1-D vector. See `docs/architecture.md` and `LIMITATIONS.md`.
- **Resumable training:** `SGD`/`Adam`/`RMSProp`/`AdamW` implement `state_dict()`/`load_state_dict()`, and so do `StepLR`/`CosineAnnealingLR`/`LinearWarmupLR` now; `save_training_state`/`load_training_state` persist model, optimizer, and (if given) scheduler state together, so a resumed run — schedule position included — is bit-for-bit identical to an uninterrupted one — see `examples/resume_training_demo.py` and `tests/test_optim.py`.
- **Predict scripts for every example:** `predict_regression.py`, `predict_moons.py`, `predict_spiral.py`, `predict_tabular.py`, and `predict_cnn_shapes.py` join `predict_xor.py`, each loading its matching checkpoint and running one prediction. See `docs/examples.md`.
- **Transformer text generation:** `char_transformer_demo.py` is a `TransformerLM`-based counterpart to `char_lstm_demo.py` — same next-character-prediction task, generated through attention instead of recurrence.

## Vectorized convolutions and two new diagnostic tools

```powershell
python .\examples\diagnostics_demo.py
```

- **`Tensor.unfold2d`, and a much faster `Conv2d`/`MaxPool2d`/`AvgPool2d`:** sliding windows are now extracted with `numpy.lib.stride_tricks.as_strided` (one vectorized NumPy call) instead of a Python loop over every output position. A 64×64 image's `Conv2d` forward+backward went from ~245ms to ~24ms in testing — roughly 10x, and the gap widens with image size — with byte-identical output and gradients to the loop-based version it replaced. See `docs/architecture.md`.
- **`explain_nan(tensor)`:** walks a computation graph forward and reports the exact operation where a NaN or Inf *first* appeared — not just that the final loss is NaN — along with a likely-cause hint (`log` of a non-positive value, division by zero, `exp` overflow, ...).
- **`explain_gradient(fn, x)`:** lists every operation on the path from `x` to `fn(x)`, each with a human-readable statement of its local derivative rule, then runs `gradcheck` and attaches the result as verification — the chain of rules shown is the literal sequence `Tensor.backward()` would execute, not a guess.
- **`GradientDebugger`:** steps through a backward pass one operation at a time — `.step()`, `.undo()` (true step-backward, not just restart-and-stop-earlier), `.step_until_magnitude_jump()` (finds exactly which op exploded a gradient), and `.inject()` (overwrite a not-yet-processed node's gradient and watch the downstream effect — a genuine "what if?" experiment).
- All three tools exist because this engine's computation graph is plain, inspectable Python objects rather than a compiled trace — see `docs/architecture.md` for why that makes them straightforward here and unusually hard to build on top of a compiled framework.
- **Second-order autodiff is now complete for every layer in the project.** `Tensor.__getitem__` supports `create_graph=True` for any indexing pattern (a differentiable scatter via a constant one-hot matrix and a single matmul), and `Tensor.unfold2d` supports it too, including through overlapping windows (a "dilate, then zero-pad" construction borrowed from how transposed convolutions work, built entirely from `reshape`/`concatenate`/`+`). That closes the last gap: `Linear`, `LayerNorm`, `BatchNorm1d`, `Dropout`, `Embedding`, `Conv2d`, `MaxPool2d`, `AvgPool2d`, every loss function, and the full `RNN`/`LSTM`/`GRU` sequence wrappers all support second-order gradients now — `hessian()` through a real `Conv2d` comes out symmetric, which only happens if the computation is actually correct. See `docs/architecture.md` and `LIMITATIONS.md`.

## 1-D convolutions, BatchNorm2d, scheduler checkpoints, and whole-model Hessians

```powershell
python -m pytest tests/test_conv1d.py -q
```

- **`Conv1d`, `MaxPool1d`, `AvgPool1d`:** the same convolutional machinery `Conv2d`/`MaxPool2d`/`AvgPool2d` use, specialized to 1-D sequence/signal data (audio, time series) instead of images, via a new `Tensor.unfold1d` — the 1-D analogue of `unfold2d`, same vectorized `as_strided` forward pass and the same dilate-then-place second-order construction, just along one spatial axis. Fully gradient-checked, first- and second-order, in `tests/test_conv1d.py`.
- **`BatchNorm2d`:** the `[N, C, H, W]` counterpart to `BatchNorm1d`, for use after `Conv2d`/`MaxPool2d` — same composed `mean`/`**2`/`**0.5` expression, just reducing over the batch and spatial axes `(0, 2, 3)` instead of only the batch axis. See `tests/test_nn_modules.py`.
- **`Embedding(..., padding_idx=...)`:** a reserved row that starts at zero and is never updated by gradient descent — composed entirely from `where()` (the gathered output at that row is routed through a frozen constant copy of itself, so the value is unaffected but no gradient flows back), no new hand-derived backward rule. See `tests/test_conv.py`.
- **`Trainer(..., accumulation_steps=...)`:** gradient accumulation — simulate a larger batch from several smaller ones when memory is tight. For a mean-reduction loss and equal-sized micro-batches this is an *exact* match to one combined batch, not an approximation — checked bit-for-bit in `tests/test_data_engine.py`.
- **`StepLR`/`CosineAnnealingLR`/`LinearWarmupLR` now implement `state_dict()`/`load_state_dict()`**, and `save_training_state`/`load_training_state` take an optional `scheduler=` argument — a resumed run now restores its exact position in the LR schedule, not just the model and optimizer. See `tests/test_optim.py::test_resumed_training_with_scheduler_matches_uninterrupted_training_exactly`.
- **`hvp`/`hessian`/`newton_step` now accept a list of `Tensor`s of any shapes**, not just one hand-flattened 1-D vector — so `hessian(loss_fn, list(model.parameters()))` works directly, flattening and concatenating internally and returning results unflattened back into the original shapes. The single-1-D-`Tensor` case is unchanged. See `minigrad/autograd.py` and `tests/test_second_order.py`.

## Architecture

```text
Tensor / ndarray
      |
      v
Forward operations (+, *, /, matmul, tanh, ReLU, softplus, sum)
      |
      +---- record parents + local backward functions
      |
      v
Dynamic computation DAG
      |
      v
Tensor.backward() -> reverse topological traversal -> gradients
      |
      v
Module parameters -> SGD / Adam -> update parameter arrays
      |
      v
Next training iteration
```

## How to grow this into an advanced project

1. **Autograd correctness:** extend the included finite-difference gradient checker to every operation and test broadcasting edge cases.
2. **More tensor operations:** reshape, transpose, axis reductions, indexing/gather, concatenation, and batched matrix multiplication.
3. **Layers:** `Dropout`, `Embedding`, `LayerNorm`, `BatchNorm`, `Conv2D`, and pooling.
4. **Losses and optimizers:** softmax cross-entropy, momentum SGD, learning-rate schedulers, gradient clipping, weight decay, and optimizer state checkpoints.
5. **Training infrastructure:** minibatch `DataLoader`, train/eval modes, deterministic seeds, metric tracking, early stopping, and experiment configs.
6. **Performance:** profile operations, compare against NumPy and PyTorch, reduce graph memory, then consider a C++ backend.
7. **Advanced compiler work:** build a static graph representation and implement simple operation fusion or constant folding.
8. **GPU (optional):** add a GPU backend only after CPU correctness is well tested; this is a substantial separate milestone.

## What makes a credible portfolio submission?

- Passing unit tests and gradient checks.
- A benchmark report with exact hardware, shapes, timing method, and framework versions.
- Training curves and a held-out evaluation set.
- A written list of unsupported operations and known limitations.
- Reproducible commands and a clean package structure.

Do not claim MiniGrad is faster than major frameworks unless you have benchmarked it under controlled, comparable conditions. Its initial goal is correctness and educational clarity.
