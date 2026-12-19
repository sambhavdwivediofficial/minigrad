# MiniGrad API Reference

Every public symbol in `minigrad`, grouped by module. For the reasoning behind the design, see [`docs/architecture.md`](architecture.md). For runnable code, see [`docs/examples.md`](examples.md). All symbols below are importable directly from `minigrad` (e.g. `from minigrad import Tensor, Linear, Trainer`), except where noted.

Each entry marks whether its backward rule is **hand-derived** (a primitive gradient rule, individually gradient-checked) or **composed** (built from other already-tested primitives — see [`docs/architecture.md`](architecture.md#4-new-primitives-are-composed-not-hand-derived-wherever-possible)).

---

## `minigrad.tensor`

### `class Tensor(data, requires_grad=False, _children=(), _op="")`
The core autodiff primitive: a NumPy array plus a gradient buffer and a position in the computation graph.

**Constructor**
| Parameter | Type | Meaning |
|---|---|---|
| `data` | array-like | Converted to `np.float64` via `np.asarray`. |
| `requires_grad` | `bool` | If `True`, `.grad` is allocated (zeros) and this tensor accumulates gradient during `.backward()`. |
| `_children`, `_op` | internal | Set automatically by operators; not meant to be passed by user code. |

**Properties**
- `.shape` → `tuple` — `data.shape`.
- `.ndim` → `int` — `data.ndim`.
- `.T` → `Tensor` — shorthand for `.transpose()` (full axis reversal). *Composed.*

**Methods**
- `.item() -> float` — scalar value; requires `data.size == 1`.
- `.numpy() -> np.ndarray` — a **copy** of `.data` (safe to mutate without affecting the graph).
- `.detach() -> Tensor` — a new leaf `Tensor` with `requires_grad=False`, copied data, no graph history. Use this before feeding a result into metrics/plots so you don't accidentally build graph you'll never call `.backward()` on.
- `.zero_grad()` — resets `.grad` to zeros (no-op if `requires_grad=False`).
- `.backward(gradient=None, create_graph=False)` — runs reverse-mode autodiff from this tensor back through the graph. `gradient=None` is only valid for scalar tensors (defaults to `1.0`); non-scalar tensors require an explicit `gradient` array of matching shape (vector-Jacobian product convention). Raises `RuntimeError` if `requires_grad=False`, raises `ValueError` on a shape mismatch. `create_graph=True` makes every touched tensor's `.grad` a differentiable `Tensor` instead of a plain array, so a second `.backward()` call can differentiate through the first one (second-order gradients) — supported through `__getitem__` for any index pattern, and through `.unfold2d()`'s own backward rule (so also through `Conv2d`/`MaxPool2d`/`AvgPool2d`); there is no remaining layer-level restriction. See [`docs/architecture.md`](architecture.md#9-second-order-autodiff-differentiating-through-backward-itself) and `minigrad.autograd` below.

**Arithmetic operators** *(all hand-derived; all support a plain Python/NumPy scalar or array on the other side, auto-wrapped into a `Tensor`)*
`+`, `-` (binary and unary), `*`, `/`, `** power` (scalar exponent only — `TypeError` on a non-scalar power), `@` (matmul — true batched matmul: both operands need at least 2 dimensions, the last two are the actual matrix multiply, and every dimension before that broadcasts like `np.matmul`; `ValueError` on fewer than 2 dimensions or a mismatched inner dimension). See [`docs/architecture.md`](architecture.md#8-true-batched-matmul).

**Reductions**
- `.sum(axis=None, keepdims=False) -> Tensor` — *hand-derived.* Axis-aware; `axis=None, keepdims=False` (the default) matches the original no-argument behaviour exactly.
- `.mean(axis=None, keepdims=False) -> Tensor` — *composed* (`sum / count`). Raises `ValueError` on an empty tensor.
- `.max(axis=None, keepdims=False) -> Tensor` — *hand-derived.* Sub-gradient convention: ties split the incoming gradient equally across every tied position.
- `.argmax(axis=None)` — **not differentiable**, returns a plain `np.ndarray` of indices, not a `Tensor`.

**Shape ops**
- `.reshape(*shape) -> Tensor` — *hand-derived* (backward is just reshaping `out.grad` back to the original shape).
- `.transpose(*axes) -> Tensor` — *hand-derived.* No arguments reverses all axes (like `np.transpose`); given axes must be a full permutation (one index per dimension).
- `.swapaxes(axis1, axis2) -> Tensor` — *composed* (builds the full permutation with just those two axes swapped and calls `.transpose(*perm)`). Supports negative axis indices. This is what `scaled_dot_product_attention` uses for `k.swapaxes(-1, -2)` regardless of how many batch dimensions `k` has.
- `.unfold2d(kernel_size, stride=1) -> Tensor` — *hand-derived.* Extracts every sliding `[kernel_size, kernel_size]` window of a `[N, C, H, W]` tensor as a single vectorized view (`numpy.lib.stride_tricks.as_strided`, no Python loop), returning shape `[N, C, H_out, W_out, kernel_size, kernel_size]`. This is what `Conv2d`/`MaxPool2d`/`AvgPool2d` are built on. See [`docs/architecture.md`](architecture.md#11-unfold2d-and-unfold1d-the-hand-derived-ops-added-for-speed-and-for-1-d-signals). Raises `ValueError` on a non-4-D input or a kernel larger than the input. Supports `create_graph=True`, including through overlapping windows (`stride < kernel_size`) — see [`docs/architecture.md`](architecture.md#9-second-order-autodiff-differentiating-through-backward-itself) for the dilate-then-place construction this uses.
- `.unfold1d(kernel_size, stride=1) -> Tensor` — *hand-derived.* The 1-D analogue of `.unfold2d()`: extracts every sliding length-`kernel_size` window of a `[N, C, L]` tensor as a single vectorized view, returning shape `[N, C, L_out, kernel_size]`. This is what `Conv1d`/`MaxPool1d`/`AvgPool1d` are built on. Raises `ValueError` on a non-3-D input or a kernel larger than the input length. Supports `create_graph=True`, including through overlapping windows, via the same dilate-then-place construction `.unfold2d()` uses, applied along the one spatial axis instead of two.
- `__getitem__(index) -> Tensor` — *hand-derived.* Supports NumPy basic and fancy/integer indexing. Backward uses `np.add.at` (first-order) or a one-hot-matmul scatter (`create_graph=True`, see [`docs/architecture.md`](architecture.md#9-second-order-autodiff-differentiating-through-backward-itself)), so **repeated indices correctly accumulate** gradient in both modes (this is what makes an embedding-style gather differentiable, including its second derivative).

**Nonlinearities** *(all hand-derived except where noted)*
- `.relu()`, `.tanh()`, `.sigmoid()` (numerically stable, branch on sign), `.softplus()` (via `np.logaddexp`), `.exp()`, `.log()` (domain `x > 0`; see [`LIMITATIONS.md`](../LIMITATIONS.md)), `.abs()` (sub-gradient `abs'(0) = 0`).
- `.log_softmax(axis=-1) -> Tensor` — *composed*, numerically stable (`x - max(x) - log(sum(exp(x - max(x))))`).
- `.softmax(axis=-1) -> Tensor` — *composed* (`log_softmax(...).exp()`).

### Module-level graph functions
- `where(condition: np.ndarray, a: Tensor, b: Tensor) -> Tensor` — *hand-derived.* `condition` is a **plain boolean NumPy array**, not a Tensor — the branch *choice* is a constant, gradient flows through the two branches only.
- `concatenate(tensors: Sequence[Tensor], axis=0) -> Tensor` — *hand-derived* (backward slices `out.grad` back into each input's region).
- `stack(tensors: Sequence[Tensor], axis=0) -> Tensor` — *composed*: `reshape` each input to insert a new size-1 axis, then `concatenate`.

---

## `minigrad.nn`

### `class Module`
Base class for every layer. Not instantiated directly.

- `.training: bool` — defaults to `True`.
- `.train(mode=True) -> Module` / `.eval() -> Module` — recursively sets `.training` on `self` and every nested `Module` (through attributes, lists, tuples, and dicts). Returns `self` for chaining.
- `.register_buffer(name, value)` / `.buffer(name) -> np.ndarray` / `.set_buffer(name, value)` — persistent non-trainable state (see [`docs/architecture.md`](architecture.md#5-module-parameters-vs-buffers)).
- `.named_parameters(prefix="")` / `.parameters()` — recursively yields every trainable `Tensor`, dotted-name style (e.g. `"layers.0.weight"`).
- `.named_buffers(prefix="")` — recursively yields every registered buffer the same way.
- `.zero_grad()` — calls `.zero_grad()` on every parameter.
- `.num_parameters() -> int` — total trainable element count.
- `.state_dict() -> dict` — parameters **and** buffers (buffer keys prefixed `__buffer__.` internally).
- `.load_state_dict(state, strict=True)` — restores both; `strict=True` raises `ValueError` on any missing/extra parameter key (buffers are always loaded best-effort).

### `class Linear(in_features, out_features, seed=None, init="he")`
`forward(x) -> x @ weight + bias`. `init` is `"he"` (default, `sqrt(2/in_features)`), `"xavier"` (`sqrt(1/in_features)`), or `"zeros"`.

### `class ReLU`, `class Tanh`, `class Sigmoid`
Stateless wrappers around `Tensor.relu()` / `.tanh()` / `.sigmoid()`.

### `class Flatten`
`forward(x)` collapses every dimension after the batch dimension: `[batch, d1, d2, ...] -> [batch, d1*d2*...]`.

### `class Dropout(p=0.5, seed=None)`
Inverted dropout. At `training=True` and `p > 0`: zeroes each element with probability `p`, rescales survivors by `1/(1-p)`. At `training=False`, or `p == 0`, it's the identity. Raises `ValueError` if `p` is not in `[0, 1)`. Each instance owns its own `np.random.Generator`.

### `class LayerNorm(normalized_shape, eps=1e-5)`
Normalizes each sample over its **last** dimension, then applies a learned `gamma`/`beta` (both shape `[1, normalized_shape]`). Identical behaviour in train and eval mode.

### `class BatchNorm1d(num_features, eps=1e-5, momentum=0.1)`
Normalizes each feature over the **batch** dimension at train time (and updates the `running_mean` / `running_var` buffers with the given `momentum`); at eval time, normalizes using the stored running statistics instead. 2-D input `[batch, num_features]` only.

### `class BatchNorm2d(num_features, eps=1e-5, momentum=0.1)`
The `[N, C, H, W]` counterpart to `BatchNorm1d`: normalizes each channel over the **batch and spatial** dimensions (`axis=(0, 2, 3)`) at train time, with `running_mean`/`running_var`/`gamma`/`beta` all shaped `(1, num_features, 1, 1)` so they broadcast directly against a 4-D input; at eval time, normalizes using the stored running statistics instead, exactly like `BatchNorm1d`. *Composed* — same `mean`/`centered**2`/`**0.5` expression as `BatchNorm1d`, just reducing over three axes instead of one.

### `class Sequential(*layers)`
`forward(x)` applies every layer in order. `.layers` is a plain Python list (so `model.layers[i]` works).

### `pad2d(x: Tensor, padding: int) -> Tensor`
Zero-pads a `[N, C, H, W]` tensor by `padding` on every side of `H` and `W`. *Composed* (via `concatenate` with zero tensors — see [`docs/architecture.md`](architecture.md#7-cnns-rnns-and-attention-pushing-composition-as-far-as-it-goes)).

### `class Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, seed=None)`
2-D convolution over `[N, C_in, H, W] -> [N, C_out, H_out, W_out]`. Built on `.unfold2d()` (window extraction) + `reshape` + a single batched `matmul` + `transpose` — the only hand-derived gradient rule involved is `unfold2d`'s own. See [`docs/architecture.md`](architecture.md#11-unfold2d-the-one-new-hand-derived-op-added-for-speed). Raises `ValueError` on non-positive channel/kernel sizes or invalid stride/padding.

### `class MaxPool2d(kernel_size, stride=None)` / `class AvgPool2d(kernel_size, stride=None)`
Non-overlapping (or strided) spatial pooling over `[N, C, H, W]`. `stride` defaults to `kernel_size`. *Composed* via `.unfold2d()` + `reshape` + `.max(axis=-1)` / `.mean(axis=-1)`.

### `pad1d(x: Tensor, padding: int) -> Tensor`
Zero-pads a `[N, C, L]` tensor by `padding` on both ends of `L`. *Composed* (via `concatenate` with zero tensors), the 1-D counterpart of `pad2d`.

### `class Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=0, seed=None)`
1-D convolution over `[N, C_in, L] -> [N, C_out, L_out]`, for sequence/signal data (audio, time series) rather than images. Built on `.unfold1d()` (window extraction) + `reshape` + a single batched `matmul` + `transpose` — the only hand-derived gradient rule involved is `unfold1d`'s own, which is the 1-D analogue of `unfold2d`. See [`docs/architecture.md`](architecture.md#11-unfold2d-and-unfold1d-the-hand-derived-ops-added-for-speed-and-for-1-d-signals). Raises `ValueError` on non-positive channel/kernel sizes or invalid stride/padding.

### `class MaxPool1d(kernel_size, stride=None)` / `class AvgPool1d(kernel_size, stride=None)`
Non-overlapping (or strided) 1-D pooling over `[N, C, L]`. `stride` defaults to `kernel_size`. *Composed* via `.unfold1d()` + `reshape` + `.max(axis=-1)` / `.mean(axis=-1)` — the 1-D counterparts of `MaxPool2d`/`AvgPool2d`.

### `class Embedding(num_embeddings, embedding_dim, seed=None, padding_idx=None)`
A lookup table: `forward(indices)` returns `weight[indices]` via `Tensor.__getitem__`'s fancy-indexing gradient (repeated indices correctly accumulate gradient — this is literally what makes a gather differentiable). `indices` is a plain integer array (or `Tensor` of indices), any shape; output shape is `indices.shape + (embedding_dim,)`. If `padding_idx` is given, that row of `weight` is initialized to zero and is never updated by gradient descent — *composed* via `where()` treating the gathered output at that row as a constant (same "route gradient to whichever branch was selected" trick `where` already uses elsewhere), so no new hand-derived backward rule was needed. Raises `ValueError` if `padding_idx` is out of range for `num_embeddings` (negative indices are normalized like NumPy's own indexing).

### Loss functions
| Function | Signature | Notes |
|---|---|---|
| `mse_loss` | `(prediction, target) -> Tensor` | `((prediction - target) ** 2).mean()`. *Composed.* |
| `mae_loss` | `(prediction, target) -> Tensor` | `(prediction - target).abs().mean()`. *Composed.* |
| `huber_loss` | `(prediction, target, delta=1.0) -> Tensor` | Quadratic for `|residual| <= delta`, linear beyond. *Composed* via `where`. |
| `binary_cross_entropy_with_logits` | `(logits, target) -> Tensor` | Numerically stable (`softplus(x) - x*target`). `target` is 0/1-valued. *Composed.* |
| `softmax_cross_entropy` | `(logits, targets) -> Tensor` | `logits: [batch, num_classes]`, `targets`: **plain integer array**, shape `[batch]` (not one-hot, not a `Tensor`). Raises `ValueError` on a bad `targets` shape. *Composed.* |
| `kl_divergence` | `(log_probs, target_probs) -> Tensor` | `KL(target || predicted)`. `log_probs` is a differentiable `Tensor` (e.g. from `.log_softmax()`); `target_probs` is a fixed (non-trainable) distribution. *Composed.* |

---

## `minigrad.optim`

### `class Optimizer(parameters)`
Base class. Raises `ValueError` if `parameters` is empty. `.zero_grad()` resets every parameter's gradient.

### `class SGD(parameters, lr=1e-2, momentum=0.0)`
Classic (optionally momentum) SGD. Validates `lr > 0` and `0 <= momentum < 1`.

### `class Adam(parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)`
Standard Adam with bias-corrected moment estimates.

### `class RMSProp(parameters, lr=1e-2, alpha=0.99, eps=1e-8, momentum=0.0)`
Exponential moving average of squared gradients; optional momentum on top of the scaled update.

### `class AdamW(parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)`
Adam with **decoupled** weight decay (Loshchilov & Hutter): decay is applied directly to the parameter (`p -= lr * weight_decay * p`), not mixed into the gradient the way "Adam + L2 penalty" does.

### Optimizer state: `.state_dict()` / `.load_state_dict(state)`
`SGD`, `Adam`, `RMSProp`, and `AdamW` all implement these: every hyperparameter (`lr`, `momentum`, `betas`, `eps`, `weight_decay`) plus every per-parameter buffer (`velocity`, `m`/`v`, `square_avg`/`momentum_buffer`) and step count `t`, as a flat `dict[str, np.ndarray]` — the same shape of dict `Module.state_dict()` returns, so both can be merged into one `.npz` (see `save_training_state` below). Restoring state makes training resume **bit-for-bit identical** to an uninterrupted run; `tests/test_optim.py::test_resumed_training_matches_uninterrupted_training_exactly` checks this directly rather than just checking the numbers "look reasonable".

### `clip_grad_norm_(parameters, max_norm) -> float`
In-place gradient clipping by global L2 norm across all given parameters. Returns the **pre-clipping** total norm (useful for logging).

### Schedulers — `StepLR(optimizer, step_size, gamma=0.1)`, `CosineAnnealingLR(optimizer, t_max, eta_min=0.0)`, `LinearWarmupLR(optimizer, warmup_steps)`
All three mutate `optimizer.lr` in place on each `.step()` call (call once per epoch or per batch, matching how you schedule). `.get_last_lr()` reads the current value back. All three also implement `.state_dict()` / `.load_state_dict(state)` — `last_epoch`, `base_lr`, the optimizer's current `lr`, and the scheduler's own hyperparameters (`step_size`/`gamma`, `t_max`/`eta_min`, or `warmup_steps`) — so a resumed run's schedule position is restored exactly, not re-derived from an epoch count. `load_state_dict` sets `optimizer.lr` directly from the saved value rather than replaying `.step()` calls, so it is exact regardless of each scheduler's own update rule.

---

## `minigrad.recurrent`

All cells and sequence wrappers below are *composed* — every gate is `matmul` + `+` + `sigmoid`/`tanh`; there is no hand-derived recurrent backward code. See [`docs/architecture.md`](architecture.md#7-cnns-rnns-and-attention-pushing-composition-as-far-as-it-goes).

### `class RNNCell(input_size, hidden_size, seed=None)`
One Elman-RNN timestep. `forward(x, h) -> h_new`, where `x: [batch, input_size]`, `h: [batch, hidden_size]`.

### `class LSTMCell(input_size, hidden_size, seed=None)`
One LSTM timestep (input/forget/cell/output gates). `forward(x, (h, c)) -> (h_new, c_new)`. The forget-gate bias `b_f` is initialized to `1.0` (not `0.0`) — the standard trick that keeps gradients from vanishing at the start of training by defaulting the cell toward "remember".

### `class GRUCell(input_size, hidden_size, seed=None)`
One GRU timestep (update/reset/candidate gates). `forward(x, h) -> h_new`.

### `class RNN(input_size, hidden_size, seed=None)` / `class LSTM(...)` / `class GRU(...)`
Sequence wrappers: `forward(x, initial_state=None)` takes `x: [batch, seq_len, input_size]`, loops the matching cell over every timestep (this loop *is* backpropagation-through-time — see [`docs/architecture.md`](architecture.md#7-cnns-rnns-and-attention-pushing-composition-as-far-as-it-goes)), and returns `(outputs, final_state)` where `outputs: [batch, seq_len, hidden_size]`. `LSTM`'s `final_state` is `(h, c)`; `RNN`/`GRU`'s is just `h`. Default `initial_state` is zeros.

---

## `minigrad.attention`

### `scaled_dot_product_attention(q, k, v, mask=None) -> Tensor`
The core attention operation on **2-D** `q, k, v: [seq_len, d_k]` (looped over batch/heads by the caller — see below). `mask`, if given, is a plain boolean `[seq_len, seq_len]` NumPy array (`True` = attend, `False` = block); implemented via `where` with `-1e9` in blocked positions before the `.softmax(axis=-1)`.

### `class MultiHeadSelfAttention(d_model, num_heads, seed=None)`
`forward(x, causal=False) -> Tensor`, `x: [batch, seq_len, d_model]`. Projects to Q/K/V, splits into `num_heads` heads of size `d_model // num_heads` (raises `ValueError` if that doesn't divide evenly), loops over `(batch, head)` calling `scaled_dot_product_attention` on each 2-D slice, `concatenate`s heads back together, and applies the output projection. `causal=True` builds a lower-triangular mask so position `t` cannot attend to any position `> t`.

### `class FeedForward(d_model, d_ff, seed=None)`
The position-wise feed-forward sublayer: `Linear(d_model, d_ff) -> ReLU -> Linear(d_ff, d_model)`, applied to every position independently (reshapes `[batch, seq, d_model]` to 2-D and back around the two `Linear` calls, since `Linear` itself is 2-D-only).

### `class TransformerEncoderBlock(d_model, num_heads, d_ff, seed=None)`
One pre-activation-style Transformer block: `x = LayerNorm(x + MultiHeadSelfAttention(x))`, then `x = LayerNorm(x + FeedForward(x))`. `forward(x, causal=False)`.

### `class TransformerLM(vocab_size, d_model, num_heads, d_ff, num_layers, max_seq_len, seed=None)`
A minimal GPT-style causal language model: `Embedding` lookup `+` a fixed `sinusoidal_positional_encoding` buffer, through `num_layers` stacked `TransformerEncoderBlock`s (always `causal=True`), to a final `Linear` projection to vocabulary logits. `forward(token_ids) -> logits`, `token_ids: [batch, seq_len]` (integers), `logits: [batch, seq_len, vocab_size]`.

### `sinusoidal_positional_encoding(seq_len, d_model) -> Tensor`
The fixed (non-trainable) sin/cos position encoding from "Attention Is All You Need", shape `[seq_len, d_model]`.

---

## `minigrad.data`

### `class Dataset`
Minimal map-style interface: subclasses implement `__len__` and `__getitem__`.

### `class TensorDataset(*arrays)`
Wraps one or more same-length NumPy arrays, e.g. `TensorDataset(features, labels)`. Raises `ValueError` if the arrays' first dimensions disagree.

### `class CSVDataset(path, target_column=-1, feature_columns=None, has_header=True, delimiter=",")`
Loads a **fully numeric** CSV into `(features, target)` pairs via `np.genfromtxt`. Raises `ValueError` on any missing/non-numeric value (see [`LIMITATIONS.md`](../LIMITATIONS.md)). `.x` / `.y` hold the full loaded arrays.

### `class DataLoader(dataset, batch_size=32, shuffle=False, seed=None, drop_last=False)`
Yields `(x_batch, y_batch, ...)` tuples of plain NumPy arrays. Shuffling uses a seeded `np.random.Generator` (reproducible). Has a vectorized fast path when `dataset` is a `TensorDataset` (fancy-indexes the whole batch at once instead of looping per-sample). `len(loader)` returns the number of batches per epoch.

---

## `minigrad.engine`

### `class History`
Plain dataclass: `.train_loss`, `.val_loss`, `.train_metrics`, `.val_metrics` — each a list, one entry appended per epoch.

### `class EarlyStopping(patience=10, mode="min", min_delta=0.0)`
`.step(value) -> bool` (returns whether `value` was a new best) and sets `.should_stop = True` once `patience` consecutive non-improving calls have occurred. `mode="max"` for metrics where higher is better (e.g. accuracy).

### Metric functions (for `Trainer(metric_fns=...)`)
- `binary_accuracy(predictions, targets, threshold=0.0) -> float` — for `binary_cross_entropy_with_logits`-style models (`predictions` are raw logits).
- `multiclass_accuracy(predictions, targets) -> float` — for `softmax_cross_entropy`-style models (`predictions: [batch, num_classes]` logits, `targets`: integer class indices).
- `r_squared(predictions, targets) -> float` — coefficient of determination, for regression.

### `class Trainer(model, optimizer, loss_fn, metric_fns=None, scheduler=None, grad_clip=None, accumulation_steps=1)`
`loss_fn(predictions, targets) -> Tensor`; `metric_fns`: `dict[str, Callable[[Tensor, targets], float]]`. `accumulation_steps` (default `1`, meaning no accumulation) lets a large effective batch be simulated from several smaller micro-batches: the loss from each micro-batch is divided by `accumulation_steps` before `.backward()`, gradients accumulate across that many consecutive batches (no `zero_grad()` in between), and the optimizer only steps once the group is complete (or the epoch's last batch is reached, so a group that doesn't evenly divide the loader still gets its gradient applied rather than silently dropped). For a mean-reduction loss (`mse_loss`, etc.) and equal-sized micro-batches, this is **exactly** equivalent to running one single batch of size `accumulation_steps * batch_size` — not merely similar — see `tests/test_data_engine.py::test_trainer_gradient_accumulation_matches_one_large_batch_exactly`, which checks the resulting parameters bit-for-bit. Raises `ValueError` if `accumulation_steps < 1`.

`.fit(train_loader, val_loader=None, epochs=100, early_stopping=None, checkpoint_path=None, verbose_every=1) -> History` — runs the full train/validate loop, restores the best (lowest `val_loss`) `state_dict()` at the end if a `val_loader` was given, and saves a checkpoint if `checkpoint_path` is given. See [`docs/architecture.md`](architecture.md#6-trainer-the-loop-decoupled-from-the-model).

---

## `minigrad.checkpoint`

- `save_checkpoint(model: Module, path) -> None` — `np.savez_compressed` of `model.state_dict()` (parameters **and** buffers). Model state only.
- `load_checkpoint(model: Module, path) -> None` — loads and calls `model.load_state_dict(...)`.
- `save_training_state(model: Module, optimizer: Optimizer, path, scheduler=None, **metadata) -> None` — saves model state **and** optimizer state **and**, if given, scheduler state **and** arbitrary extra scalars (e.g. `epoch=30`, `best_val_loss=0.11`) together in one `.npz`, prefixed `model.`/`optimizer.`/`scheduler.`/`meta.` internally so none of the four collide. This is the function to use for resumable training; `save_checkpoint` alone is not enough to resume with identical behaviour, because it has no optimizer moment estimates (or scheduler position) to restore.
- `load_training_state(model: Module, optimizer: Optimizer, path, scheduler=None) -> dict` — restores model and optimizer state (calling `model.load_state_dict` and `optimizer.load_state_dict`), and scheduler state too if `scheduler` is given (raising `ValueError` if the checkpoint was saved without one), then returns the `metadata` dict (values come back as 0-d NumPy arrays; use `int(...)` / `float(...)` to unwrap a scalar). See `examples/resume_training_demo.py` for a full before/after comparison against uninterrupted training, and `tests/test_optim.py::test_resumed_training_with_scheduler_matches_uninterrupted_training_exactly` for the scheduler case.

---

## `minigrad.autograd`

Second-order autodiff, built on `Tensor.backward(create_graph=True)` (see [`docs/architecture.md`](architecture.md#9-second-order-autodiff-differentiating-through-backward-itself) for how that works internally). Every op in the project — including `Conv2d`, `MaxPool2d`, and `AvgPool2d` — supports `create_graph=True` now; every function below works through any model built from this library's layers, with no remaining restriction.

### `grad(output: Tensor, inputs: Tensor | Sequence[Tensor], create_graph=False)`
Convenience wrapper: zeroes `.grad` on every tensor in `inputs`, calls `output.backward(create_graph=create_graph)`, and returns the resulting `.grad` for each input (a single value if `inputs` was a single `Tensor`, a list otherwise). `output` must be a scalar `Tensor`; every tensor in `inputs` must have `requires_grad=True`. Chaining two calls — the second with `create_graph=False` on a scalar built from the first call's (Tensor-valued) result — is how to get a second derivative without touching `.backward()` directly.

### `hvp(fn: Callable, x: Tensor | Sequence[Tensor], v)`
Hessian-vector product `H @ v` for a scalar function `fn`, computed in exactly **two** backward passes (Pearlmutter's trick) — the full Hessian is never materialized, which matters once `x` has more than a handful of elements. `x` is either a single 1-D `Tensor` (`fn` is called as `fn(x)`, `v` is one array matching `x`'s shape, the result is one array) or a list/tuple of `Tensor`s of **any** shapes/ranks (`fn` is called as `fn(x_list)` with a list of fresh Tensors in the same order and shapes, `v` is a matching list of arrays, the result is a matching list of arrays) — this is what lets `x` be something like `list(model.parameters())` instead of one hand-flattened vector. Raises `ValueError` if a single-`Tensor` `x` isn't 1-D, or if `v`'s structure (length, or any individual shape) doesn't match `x`'s.

### `hessian(fn: Callable, x: Tensor | Sequence[Tensor]) -> np.ndarray`
The full Hessian matrix over the (flattened and concatenated, if `x` is a list) parameter space, built by calling `hvp` once per standard basis vector (`O(n)` double-backward passes for `n` total elements across every tensor in `x`).

### `newton_step(fn: Callable, x: Tensor | Sequence[Tensor], damping=1e-6)`
One step of damped Newton's method: `x - (H + damping·I)⁻¹g`, over the same flattened space `hessian()` uses, returned unflattened back into `x`'s original single-`Tensor`-or-list structure and shapes. For a true quadratic `fn`, a single call with `damping=0` lands exactly on the minimum — see `tests/test_second_order.py::test_newton_step_reaches_quadratic_minimum_in_one_step` (single-tensor) and `test_newton_step_multi_tensor_reaches_quadratic_minimum_in_one_step` (list of differently-shaped tensors).

---

## `minigrad.diagnostics`

Two tools that read a computation graph's own `_prev`/`_op` structure to explain it back to you — see [`docs/architecture.md`](architecture.md#12-diagnostics-making-the-graphs-own-structure-explain-itself) for why this is only straightforward because MiniGrad's graph is plain Python objects. `examples/diagnostics_demo.py` runs both on several realistic scenarios.

### `explain_nan(tensor: Tensor) -> NaNReport`
Walks the graph feeding `tensor` and finds the **first** node (in forward order) whose data contains a NaN or Inf. Returns a `NaNReport`:
- `.found: bool`
- `.op: str` — the operation that produced the bad value (or `"input"` if a leaf tensor already contained it)
- `.shape`, `.bad_count`, `.total_count`
- `.hint: str | None` — a specific likely-cause suggestion for common culprits (`log`, `/`, `exp`, `pow(0.5)`, `sigmoid`)
- `.path_from_root: list[str]` — one path of op names from the bad node back to `tensor`
- `.summary() -> str` (also `__repr__`) — the human-readable report; see the examples above for its exact shape.

If several branches independently produce NaNs at the same point in the graph, only one is reported — a fast way to find *a* root cause, not an exhaustive audit (see `LIMITATIONS.md`).

### `explain_gradient(fn, x: Tensor, eps=1e-6, atol=1e-5, rtol=1e-3) -> GradientDerivation`
For a scalar `fn(x)`, lists every op on the path from `x` to the output together with a human-readable statement of its local derivative rule, then runs `gradcheck` and attaches the result as verification. Returns a `GradientDerivation`:
- `.steps: list[tuple[str, str]]` — `(op_name, rule_text)` pairs, in forward order
- `.verified: bool`, `.max_absolute_error`, `.max_relative_error` — the backing `gradcheck` result
- `.summary() -> str` (also `__repr__`)

Raises `ValueError` if `fn(x)` isn't scalar or `x.requires_grad` is `False`. Works through any composed layer, including `Conv2d` (where it lists `unfold2d` as one of the steps).

### `class GradientDebugger(output: Tensor, gradient=None)`
Steps through `output.backward()`'s traversal one node at a time instead of running it all at once. `output` must be scalar unless `gradient` is given explicitly (same convention as `Tensor.backward()`). See [`docs/architecture.md`](architecture.md#12-diagnostics-making-the-graphs-own-structure-explain-itself).

- `.step() -> StepRecord` — runs exactly one node's `_backward()` (the next one in `backward()`'s own reverse-topological order) and returns a snapshot of what happened. Raises `StopIteration` once the pass is complete.
- `.step_all() -> list[StepRecord]` — runs every remaining step; the result is identical to calling `output.backward()` directly.
- `.undo() -> StepRecord` — reverses the most recent step, restoring every parent's gradient to what it was immediately before that step. Raises `IndexError` if no steps have been taken.
- `.step_until_magnitude_jump(factor=10.0) -> StepRecord | None` — auto-steps until one step's outgoing gradient norm exceeds `factor` times the previous step's, and returns that step (or `None` if the pass completes with no such jump). The fast way to find *which operation* exploded a gradient.
- `.peek_grad(tensor) -> np.ndarray | None` — the tensor's current accumulated gradient, without changing anything.
- `.peek_next_node() -> Tensor | None` — the tensor whose `_backward()` the *next* `.step()` call will run; `None` if the pass is already complete.
- `.current_node() -> Tensor | None` — the tensor whose `_backward()` the *most recent* `.step()` call ran.
- `.inject(tensor, new_grad)` — overwrites `tensor.grad`, for a genuine "what if this gradient had been different?" check on the rest of the replay. Only valid on a node `peek_next_node()` would return (or anything further still unprocessed) — raises `ValueError` if `tensor`'s turn has already passed, since the contribution it would have pushed is already gone.
- `.reset()` — starts the same replay over from the beginning.
- `.total_steps`, `.pointer`, `.remaining()`, `.is_done()`, `.history` (the list of every `StepRecord` produced so far), `.timeline()` (all of `.history`, pretty-printed).

### `class StepRecord`
One `.step()` call's result: `.index`, `.node_op`, `.node_shape`, `.grad_before`, `.grad_after`, `.parent_ops`, `.has_nan_or_inf`, and `.summary()` (also `__repr__`).

---

## `minigrad.testing`

### `class GradcheckResult`
Frozen dataclass: `.passed: bool`, `.max_absolute_error: float`, `.max_relative_error: float`.

### `gradcheck(fn, x: Tensor, eps=1e-6, atol=1e-5, rtol=1e-3) -> GradcheckResult`
Central finite-difference check of a single-`Tensor`-input, scalar-`Tensor`-output function against MiniGrad's own `.backward()`. `x` must have `requires_grad=True`.

### `gradcheck_multi(fn, tensors, eps=1e-6, atol=1e-5, rtol=1e-3) -> list[GradcheckResult]`
Same idea for a function of **several** `Tensor` inputs (e.g. `matmul`, `concatenate`, `where`) — one `GradcheckResult` per input tensor, in the order given.

---

## `minigrad.visualization`
*(Not imported by `minigrad/__init__.py` — import explicitly: `from minigrad.visualization import ...`. Requires the optional `viz` extra: `pip install -e ".[viz]"`.)*

- `plot_loss_curve(history: History, path, title="Training loss") -> None` — saves a PNG of `history.train_loss` (and `history.val_loss`, if present).
- `plot_decision_boundary(model, x, y, path, resolution=200, title="Decision boundary", multiclass=False) -> None` — for a `[N, 2] -> logits` model. `multiclass=False` (default) uses `sign(logit)`; `multiclass=True` uses `argmax` over multiple output logits.

Both raise a clear `ImportError` (not a matplotlib traceback) if matplotlib isn't installed.
