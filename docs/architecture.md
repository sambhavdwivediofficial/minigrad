# MiniGrad Architecture

This document explains *how* MiniGrad works internally: how a `Tensor` builds a computation graph, how `backward()` turns that graph into gradients, and how the layers on top (`nn`, `optim`, `data`, `engine`) are assembled from that one primitive. For *what* each function does, see [`docs/api.md`](api.md). For runnable demonstrations, see [`docs/examples.md`](examples.md).

## 1. The core idea: a tape of local derivatives

Every numerical framework with automatic differentiation is built on one idea: **if you know the local derivative of every small operation, the chain rule lets you compose them into the derivative of an arbitrarily large expression.** MiniGrad implements this the simplest possible way — define-by-run, reverse mode, no compilation step.

A `Tensor` is a NumPy array plus four extra fields:

```text
Tensor
 ├── data            the actual numbers (np.ndarray, float64)
 ├── requires_grad   should this tensor accumulate a gradient?
 ├── grad            the accumulated gradient (same shape as data, or None)
 ├── _prev            the tensors that produced this one (its parents)
 ├── _op              a short label, for debugging/printing
 └── _backward        a closure: "given out.grad, add my share into each parent's .grad"
```

`_prev` and `_backward` are the whole trick. Every operator (`+`, `*`, `matmul`, `relu`, `reshape`, ...) does two things when called:

1. Computes the forward result eagerly, in NumPy, right away (this is "define-by-run" — there is no separate graph-building phase).
2. Wires up a `Tensor` for that result whose `_prev` points at the input tensor(s), and whose `_backward` closure captures everything it needs (the inputs, the output's own data, broadcasting shapes) to compute *local* derivatives once called.

```python
def __mul__(self, other):
    other = other if isinstance(other, Tensor) else Tensor(other)
    out = Tensor(self.data * other.data, self.requires_grad or other.requires_grad, (self, other), "*")

    def _backward():
        if self.requires_grad:
            self.grad += _unbroadcast(other.data * out.grad, self.data.shape)
        if other.requires_grad:
            other.grad += _unbroadcast(self.data * out.grad, other.data.shape)

    out._backward = _backward
    return out
```

Notice what `_backward` does *not* do: it does not recurse into `self._backward()` or `other._backward()`. It only computes **this operation's** local contribution and adds it into the parents' `.grad`. Who calls every node's `_backward` exactly once, in the right order, is a separate concern — that's `backward()`.

## 2. `backward()`: topological sort, then walk it in reverse

```python
def backward(self, gradient=None):
    ...
    topo: list[Tensor] = []
    visited: set[int] = set()

    def build(node):
        if id(node) in visited:
            return
        visited.add(id(node))
        for parent in node._prev:
            build(parent)
        topo.append(node)

    build(self)
    self.grad += gradient
    for node in reversed(topo):
        node._backward()
```

`build()` is a depth-first post-order traversal: a node is only appended to `topo` *after* all of its parents have been appended. That guarantees `topo` is a valid topological order of the DAG. Reversing it means: **process the loss first, then everything that fed the loss, and so on backward to the leaves.** By the time any node's `_backward()` runs, every node that depends on it (every "child" in the forward graph) has already deposited its contribution into that node's `.grad` — so `.grad` is complete and correct the moment it is read.

This is why a tensor used in **more than one place** still gets the right gradient: `_prev` can list it as a parent of several different output nodes, `visited` ensures it is only scheduled once in `topo`, but every one of those output nodes' `_backward()` calls independently does `self.grad += ...` — the contributions *accumulate* rather than overwrite. `tests/test_autograd.py::test_shared_tensor_contributes_through_multiple_paths` exists specifically to pin this behaviour down.

## 3. Broadcasting: forward is automatic, backward is not

NumPy broadcasts `(3, 4) + (1, 4)` to `(3, 4)` automatically. Autodiff has to **undo** that broadcast on the way back: a gradient that arrives with shape `(3, 4)` needs to be summed back down to `(1, 4)` before it can be added into a parameter that only had shape `(1, 4)` to begin with (otherwise the shapes would not even match, and semantically, "all the positions that one row fed" must have their gradients summed into that row). That is exactly what `_unbroadcast` does:

```python
def _unbroadcast(grad, target_shape):
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(target_shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(target_shape)
```

Every binary op (`+`, `*`, `/`, `where`) routes its backward contribution through `_unbroadcast`. Axis-reducing ops (`sum`, `mean`, `max`) go the other way: `_expand_reduced_grad` re-inserts the size-1 dimensions a `keepdims=False` reduction removed, so the stored `out.grad` can broadcast back up against the original input shape. `tests/test_autograd.py` sweeps a matrix of shape combinations against both directions.

`@` (matmul) has its own version of this, `_unbroadcast_matmul`, because matmul broadcasting is not quite the same rule: only the *leading batch dimensions* of `np.matmul(a, b)` broadcast (the way `(4, 1, 3, 5) @ (4, 6, 5, 2)` broadcasts to batch shape `(4, 6)`); the trailing two dimensions are the actual matrix multiply and are never broadcast. `_unbroadcast_matmul` is the same while-loop-then-per-axis-sum idea as `_unbroadcast`, just applied to `grad.shape[:-2]` against `target_shape[:-2]` and leaving the last two dimensions alone.

## 4. New primitives are *composed*, not hand-derived, wherever possible

A hand-derived backward rule is the highest-risk code in the whole project — one sign error and training silently diverges. MiniGrad's strategy for every "advanced" primitive added after the original five ops (`+ - * / matmul`) is: **derive it in terms of ops that are already gradient-tested, and let the chain rule do the rest.**

- `log_softmax(x) = (x - max(x)) - log(sum(exp(x - max(x))))` is written as literal Tensor arithmetic (`sub`, `max`, `exp`, `sum`, `log`) — not a single fused kernel with a hand-written Jacobian. Its correctness is a *consequence* of `max`, `exp`, `sum`, and `log` each being individually correct.
- `softmax_cross_entropy` is `-log_softmax(logits)[batch_indices, targets].mean()` — i.e. `log_softmax` plus fancy-indexing (`__getitem__`) plus `mean`. No cross-entropy-specific backward code exists anywhere.
- `LayerNorm.forward` and `BatchNorm1d.forward` are plain Tensor expressions using `mean(axis=...)`, `**0.5`, `/` — not a fused normalization kernel.
- `huber_loss` is `where(|diff| <= delta, quadratic_branch, linear_branch).mean()`, where `where` itself has exactly one hand-derived backward rule (route the gradient to whichever branch was selected, treating the boolean mask as a constant).
- `stack(tensors, axis)` is implemented as "insert a size-1 axis into each tensor via `reshape`, then `concatenate`" — it has no backward rule of its own at all.

This is deliberate: every genuinely new hand-written backward rule (there are only a handful — `+ *  / ** matmul sum max reshape transpose getitem exp log abs where concatenate`) is small enough to gradient-check in isolation, and everything else inherits correctness for free. `docs/api.md` marks which primitives are hand-derived vs. composed.

## 5. `Module`: parameters vs. buffers

A `Module` tree (e.g. `Sequential(Linear(...), BatchNorm1d(...), ...)`) is walked recursively by `named_parameters()` / `named_buffers()`, which descend through `Module.__dict__`, lists, tuples, and dicts looking for:

- **`Tensor` instances with `requires_grad=True`** → these are *parameters*. They are what `optimizer.step()` updates and what `.zero_grad()` resets.
- **plain NumPy arrays registered via `register_buffer()`** → these are *buffers*. `BatchNorm1d`'s running mean/variance are the only example in this codebase. Buffers are *not* touched by any optimizer, but they *are* part of the model's state — `state_dict()` / `load_state_dict()` include both, prefixing buffer keys with `__buffer__.` internally so a checkpoint round-trips both kinds of state without collision.

`Module.train(mode)` / `.eval()` walk the same tree and flip every submodule's `self.training` flag recursively — this is what makes `Dropout` turn into the identity function and `BatchNorm1d` switch from "normalize using this batch's statistics" to "normalize using the stored running statistics" without the caller needing to touch each layer individually.

## 6. `Trainer`: the loop, decoupled from the model

`Trainer._run_epoch()` is the same ~15 lines every one of the example scripts used to hand-roll independently: iterate a `DataLoader`, zero gradients, forward, compute loss, backward, optionally clip gradients, step the optimizer, accumulate a running loss/metric average. The only things a caller supplies are a `Module`, an `Optimizer`, a `loss_fn(predictions, targets) -> Tensor`, and optionally a dict of `metric_fns`. Because `loss_fn` and `metric_fns` are plain callables, `Trainer` has no idea whether it is doing binary classification, multiclass classification, or regression — that knowledge lives entirely in which loss function the caller passed in. This is why `examples/regression_demo.py`, `examples/moons_spiral_classification.py`, and `examples/tabular_csv_demo.py` share one engine instead of three.

With `accumulation_steps > 1`, the "zero, step" half of that loop moves outside the per-batch iteration: `zero_grad()` happens once per *group* of `accumulation_steps` micro-batches rather than once per micro-batch, each micro-batch's loss is divided by `accumulation_steps` before `.backward()` (so the *sum* of what's pushed into `.grad` across the group matches the gradient of the group's combined mean loss), and `optimizer.step()` fires only once the group is complete — or the loader's last batch is reached, so a trailing partial group still gets applied rather than silently discarded. Nothing here is a new primitive: it's the same `.grad` accumulation-across-`.backward()`-calls behavior Section 2 already describes (`_accumulate_grad` doing `+=` rather than `=`), just left deliberately un-zeroed for a few extra calls instead of one.

`EarlyStopping` and "keep the best `state_dict()` seen so far, restore it at the end" are implemented inside `Trainer.fit()` for the same reason `train_xor.py` originally implemented them inline — except now every example gets them for free.

## 7. CNNs, RNNs and attention: pushing composition as far as it goes

Section 4 made a claim: most "advanced" primitives should be *composed*, not hand-derived. `Conv2d`, `MaxPool2d`, the recurrent cells, and the attention mechanism are the real test of that claim, because they are exactly the layers a reader would expect to need custom backward math.

**`Conv2d` has almost no convolution-specific gradient code — just one, in `unfold2d` (Section 11).** The forward pass works in three composed steps:
1. *unfold the input*: `x.unfold2d(kernel_size, stride)` produces every `[N, C_in, kH, kW]` sliding window as one vectorized NumPy view (Section 11 — this used to be a Python loop over `(i, j)`; it no longer is).
2. *reshape and fold heads into the window axis*: `[N, C_in, H_out, W_out, kH, kW] -> [N, H_out, W_out, C_in*kH*kW]`.
3. *one batched matmul* against the flattened `[C_in*kH*kW, C_out]` kernel (broadcasting the kernel across the `N`, `H_out`, `W_out` dimensions — see Section 8), then `transpose` back to `[N, C_out, H_out, W_out]`.

`tests/test_conv.py::test_conv2d_gradcheck_all_inputs` is really testing whether the *composition* is wired correctly, not whether any new calculus is correct — besides `unfold2d` itself, there isn't any new calculus. `MaxPool2d` / `AvgPool2d` are the same idea with `.max(axis=...)` / `.mean(axis=...)` standing in for the matmul step. `padding` is implemented as `concatenate`-ing zero tensors around the border (`pad2d`) rather than as its own op.

**The recurrent cells (`RNNCell`, `LSTMCell`, `GRUCell`) are even more direct**: every gate is `(x @ W_x + h @ W_h + b)` through a `sigmoid`/`tanh`, and every cell/hidden-state update is `+`/`*` between the results. `RNN`/`LSTM`/`GRU` then just call the cell once per timestep in a Python `for` loop and `stack` the outputs — this *is* backpropagation-through-time, made visible rather than hidden behind a fused kernel: unrolling the loop literally builds one node per timestep in the same computation graph section 1–2 already described, so `.backward()` differentiates through time for free. This loop is inherent to recurrence (each step genuinely depends on the previous one) and is not a batched-matmul question.

**Multi-head self-attention** composes a single batched `@` across `(batch, heads)` at once, `.swapaxes(-1, -2)`, `.softmax(axis=-1)`, `where` (for the causal mask), and `reshape`/`.transpose()` (to split heads out of `d_model` and merge them back). `MultiHeadSelfAttention.forward` projects `x` to Q/K/V, reshapes each to `[batch, seq_len, num_heads, d_k]` and `.transpose(0, 2, 1, 3)`s to `[batch, num_heads, seq_len, d_k]`, then calls `scaled_dot_product_attention` — itself four lines of composed Tensor arithmetic — exactly **once**, letting batched matmul handle every `(batch, head)` pair at once instead of looping over them in Python (see Section 8 for why that loop used to be necessary and isn't anymore). `TransformerEncoderBlock` wraps that in the standard residual-plus-`LayerNorm` sandwich around attention and a position-wise `FeedForward`, and `TransformerLM` stacks several blocks behind an `Embedding` lookup and a fixed (non-trainable) `sinusoidal_positional_encoding` buffer, with `causal=True` so position `t` can never attend to position `> t` — `tests/test_attention.py::test_causal_mask_blocks_future_positions` checks this directly, by perturbing a future token and confirming earlier outputs are unchanged, not just that gradients check out.

The practical payoff of building things this way: `tests/test_recurrent.py::test_lstm_can_memorize_a_short_repeating_sequence` and `tests/test_attention.py::test_transformer_lm_can_memorize_a_short_repeating_sequence` don't just gradient-check individual pieces — they train `LSTM` and `TransformerLM` on a toy next-character task end to end and assert the loss actually drops near zero. That only works if every composed piece, all the way down to `Tensor.__add__`, is correct — which is exactly the point of insisting on composition over hand-derived shortcuts.

## 8. True batched matmul

The original `@` only accepted two 2-D operands, which is why `Conv2d` had to flatten `[N, H_out*W_out, ...]` down to one giant 2-D matrix and `MultiHeadSelfAttention` had to loop over `(batch, head)` pairs in Python. `@` now mirrors `np.matmul`'s own rule: both operands need at least 2 dimensions, the **last two** dimensions are the actual matrix multiply (`(..., m, n) @ (..., n, p) -> (..., m, p)`), and every dimension *before* that broadcasts the same way `+` or `*` would.

The backward rule is the direct generalization of the 2-D one — `grad_a = out.grad @ b.swapaxes(-1, -2)`, `grad_b = a.swapaxes(-1, -2) @ out.grad` — using `np.matmul` (for plain gradients) so it also broadcasts correctly, then `_unbroadcast_matmul` (Section 3) to undo any batch-dimension broadcasting. This is still one hand-derived rule, not twelve: the same `__matmul__` now just handles 2-D as the special case where there are zero batch dimensions, and `tests/test_multi_input_ops.py` gradient-checks it across 3-D, 4-D, and mixed-rank broadcasting shapes, plus confirms the plain 2-D case is byte-for-byte unaffected.

The payoff, beyond `MultiHeadSelfAttention` losing its loop: `Linear.forward` (`x @ self.weight + self.bias`) now accepts `x` of **any** rank — `[batch, in_features]` or `[batch, seq_len, in_features]` — with zero code changes, because NumPy already treats a plain 2-D weight matrix as implicitly batch-broadcasting against a higher-rank input. `FeedForward` and `TransformerLM.output_projection` used to manually flatten `[batch, seq, d_model]` to 2-D and reshape back around every `Linear` call; that flattening is gone now, since `Linear` just works directly on the 3-D tensor.

## 9. Second-order autodiff: differentiating through `backward()` itself

Every example above produces a first derivative: call `.backward()`, read `.grad`. Section 2 described `.grad` as always ending up a plain NumPy array — which is exactly what makes a *second* derivative impossible to get by calling `.backward()` again: there's no graph left to differentiate, `.grad` is just numbers.

`Tensor.backward(gradient=None, create_graph=False)` adds one new branch to that story. When `create_graph=True`, the seed gradient starts life as a `Tensor` instead of a NumPy array, and `_accumulate_grad` — the single helper every `_backward` closure calls to deposit its contribution — notices the difference: if the incoming contribution is a `Tensor`, it accumulates via `self.grad + contribution` (building graph) instead of `self.grad += contribution` (mutating an array). Every hand-derived closure in `tensor.py` has a `isinstance(out.grad, Tensor)` branch that computes the *same* local derivative, but as Tensor arithmetic (`other * out.grad` instead of `other.data * out.grad`) rather than raw NumPy. Because that Tensor arithmetic goes through the exact same `+`, `*`, `matmul`, `reshape` and so on that are already gradient-tested, the result — `.grad` as a `Tensor` with its own `_prev`/`_backward` — is itself a fully valid node in a new graph, ready for a second `.backward()` call.

Where this is honest about its limits: the smooth ops (`tanh`, `sigmoid`, `exp`, `log`, `**`) recompute their *local derivative* as a differentiable expression of the input itself — e.g. `tanh`'s Tensor-mode backward is `(1 - self.tanh()**2) * out.grad`, using `self.tanh()` (a fresh, differentiable call) rather than the cached forward value — so differentiating through them a second time is mathematically correct, not just plumbing. `max`, `abs`, and `where`'s backward rules multiply by a NumPy-derived constant mask (which positions were the maximum, which branch was selected) exactly as in first-order mode — appropriate, since those masks really are locally constant (the second derivative of a kink is zero almost everywhere) — but it does mean the mask itself was computed once, from the original forward pass, not re-derived.

`Tensor.__getitem__` *does* get a Tensor-mode branch, and it's worth spelling out because the trick generalizes further than it first looks. Any `self.data[index]` — a basic slice, a fancy integer array, a tuple of arrays, any valid NumPy indexing expression — maps every output position to **exactly one** source position in `self.data` (indexing is always a selection, never a combination; only *repeated* reads of the same source position create the need for accumulation on the way back). That means the whole operation, for any index at all, can be written as one selection matrix: build a placeholder `np.arange(self.data.size).reshape(self.data.shape)`, apply the *same* `index` to it, and the result tells you, for every output element, which flat position of the input it came from. Turn that into a `(K, V)` one-hot matrix (`K` = output size, `V` = input size, one-hot encoding "output row k reads input position V[k]") and the whole backward pass is `grad_input = one_hot.T @ grad_output` — a single matmul, where the one-hot matrix is a NumPy-derived constant (nothing to differentiate, just like `max`'s mask) and the matmul itself is already fully Tensor-mode-ready (Section 8). Repeated indices fall out of this for free: if two output positions share a source, that source's row in the one-hot matrix has two columns set, and the matmul naturally sums both contributions. `tests/test_second_order.py` checks this with a genuinely adversarial case — an index with a repeated entry — against both the closed-form second derivative and an independent finite-difference-of-the-gradient check, and separately confirms the fix cascades automatically to `Embedding`, `softmax_cross_entropy`, and the full `RNN`/`LSTM`/`GRU` sequence wrappers without touching any of their code, for the same composition reason everything else in this document inherits correctness for free.

`Tensor.unfold2d` (Section 11) needed a different trick, because this is exactly where the one-hot approach stops working: with overlapping windows (`stride < kernel_size`), the *backward* direction is "add several different output contributions into the same input position" at a *regular, strided* pattern, not a scatter from a precomputed index map. The construction that does work borrows directly from how transposed/strided convolutions are implemented in every major framework: **dilate, then place**. For each kernel offset `(i, j)`, take the `[N, C, h_out, w_out]` slice of the incoming gradient for that offset and insert `stride - 1` zeros between every consecutive element along both spatial axes (`_dilate_axis`, built from `reshape` + `concatenate` + a slice to trim the trailing overhang) — this turns the `h_out`-long sequence of values at positions `0, 1, 2, ...` into the same values at positions `0, stride, 2*stride, ...`, which is exactly the spacing a stride-`stride` window grid has. Then `_place_at_offset` zero-pads that dilated tensor (again via `concatenate`) so position 0 lands at the window's true starting offset `i` within the full `H`. Doing this for every one of the `kernel_size * kernel_size` offsets and summing the results with ordinary `+` reconstructs precisely what the NumPy-mode backward's `grad_full[..., i:i+stride*h_out:stride, ...] += ...` loop computes — except every operation involved (`reshape`, `concatenate`, slicing, `+`) is already Tensor-mode-ready, so the whole construction is differentiable with no new hand-derived math at all. `tests/test_conv.py` checks this against the existing NumPy-mode backward (should be identical) and against an independent finite-difference of the gradient, specifically with overlapping windows, since that's the case the one-hot trick couldn't cover. A `Conv2d`'s Hessian coming out symmetric (`tests/test_conv.py` and the `hessian()` example below both check this) is a meaningful confirmation, not a formality: a Hessian that is *not* symmetric is a sure sign of a bug, by Clairaut's theorem on mixed partial derivatives — the test passing is a nontrivial, specific correctness signal.

As of this fix, every op in the project supports `create_graph=True` — there is no remaining layer-level restriction. `Linear`, `LayerNorm`, `BatchNorm1d`, `Dropout`, `Embedding`, `Conv2d`, `MaxPool2d`, `AvgPool2d`, every loss function, a single `RNNCell`/`LSTMCell`/`GRUCell` call, and the full `RNN`/`LSTM`/`GRU` sequence wrappers all inherit it automatically, for the same reason they inherit first-order correctness: they're expressions built from already-covered pieces, not new code paths.

`minigrad/autograd.py` wraps the raw mechanism in a small functional API: `grad(output, inputs, create_graph=False)` calls `.backward()` and reads back `.grad` for the requested inputs; `hvp(fn, x, v)` computes a Hessian-vector product in exactly two backward passes (Pearlmutter's trick — `backward(create_graph=True)` once for the gradient, then one more plain `backward()` on `(grad * v).sum()`) without ever materializing the full Hessian; `hessian(fn, x)` calls `hvp` once per input dimension to build the full matrix; and `newton_step` solves one damped Newton update `x - H⁻¹g` from a single `hessian()` + `grad` call. `tests/test_second_order.py::test_newton_step_reaches_quadratic_minimum_in_one_step` is the sharpest correctness check in the test suite for this feature: Newton's method reaches the *exact* minimum of a quadratic in one step if and only if the Hessian is exactly right, so that test passing is a strong, specific signal — not just "some second derivative came out", but "this second derivative is the real one".

## 11. `unfold2d` and `unfold1d`: the hand-derived ops added for speed and for 1-D signals

Every op added after the original five (`+ - * / matmul`) has, so far, been built by composing already-tested pieces (Section 4) — except one. The original `Conv2d`/`MaxPool2d`/`AvgPool2d` extracted their sliding windows with a Python `for i in range(h_out): for j in range(w_out):` loop, calling `Tensor.__getitem__` once per output position. That is correct (every test passed) but it means the number of graph nodes — and Python-level overhead — grows with the *image resolution*, not the kernel size. A 112×112 image has 12,544 output positions; a 16×16 image has 256. That difference is exactly why `LIMITATIONS.md` used to say Conv2d "is not for anything approaching real photo resolution."

`Tensor.unfold2d(kernel_size, stride)` replaces that loop with `numpy.lib.stride_tricks.as_strided`: instead of copying out each `[N, C, kH, kW]` window one at a time, it constructs a single NumPy *view* of shape `[N, C, H_out, W_out, kH, kW]` over the *same underlying memory*, by handing NumPy a custom stride pattern (`window_strides = (s0, s1, s2*stride, s3*stride, s2, s3)`, taken straight from the input's own `.strides` — not assumed, so it's safe even on a non-contiguous or Fortran-ordered array). Reading position `[n, c, i, j, :, :]` of that view reads exactly the window the convolution kernel would see at output position `(i, j)` — overlapping windows and all — without NumPy copying a single byte to build it. This is the standard "im2col via stride tricks" technique, and it turns the whole windowing step into one vectorized C call instead of thousands of Python-level `Tensor` operations.

The backward pass cannot be a view trick — scattering a gradient *back* into overlapping windows means positions that were read by more than one window need their contributions *added*, and a strided view has no way to express "add here, don't overwrite." So `unfold2d`'s backward keeps a Python loop — but over `kernel_size * kernel_size` offsets `(i, j)`, not over `h_out * w_out` output positions:

```python
for i in range(kernel_size):
    for j in range(kernel_size):
        grad_full[:, :, i : i + stride*h_out : stride, j : j + stride*w_out : stride] += out.grad[:, :, :, :, i, j]
```

For a 3×3 kernel that's 9 iterations, regardless of whether the image is 16×16 or 512×512 — exactly the inversion of cost the forward pass needed. Each iteration still vectorizes the add over every output position at once via NumPy slicing. `tests/test_conv.py` gradient-checks this across multiple kernel/stride combinations (including overlapping-window cases, where the accumulation actually matters) and separately confirms the new `Conv2d` produces byte-identical output and gradients to the original loop-based version it replaced — correctness didn't change, only how fast the project can get to it. A direct benchmark in the same test session: a 64×64 image went from ~245ms to ~24ms for one `Conv2d` forward+backward — roughly 10x, and the gap widens as images get bigger, since the old cost scaled with resolution and the new one doesn't.

As Section 9 describes, `unfold2d` now also supports `create_graph=True`, including through overlapping windows, via the "dilate, then place" construction — so this is no longer a gap; `Conv2d`, `MaxPool2d`, and `AvgPool2d` all inherit second-order support automatically.

`Tensor.unfold1d(kernel_size, stride)` is the direct 1-D specialization of the same two ideas: `numpy.lib.stride_tricks.as_strided` for the forward view (one spatial axis instead of two, so `window_shape = (N, C, L_out, kernel_size)` and `window_strides = (s0, s1, s2*stride, s2)`), and a Python loop over just `kernel_size` offsets for the backward pass (instead of `kernel_size * kernel_size`, since there's only one spatial axis to scatter into). Its `create_graph=True` path reuses the *exact same* `_dilate_axis` and `_place_at_offset` helpers `unfold2d`'s second-order path already uses — applied along one axis instead of two — rather than writing a new dilate/place construction from scratch; `_unfold1d_backward_tensor` is a handful of lines shorter than `_unfold2d_backward_tensor` for exactly that reason. `Conv1d`, `MaxPool1d`, and `AvgPool1d` are then composed from `unfold1d` + `reshape` + `matmul`/`max(axis=-1)`/`mean(axis=-1)`, the same pattern Section 7 describes for the 2-D versions — no new hand-derived gradient code beyond `unfold1d` itself, and `tests/test_conv1d.py` gradient-checks it (first- and second-order, including overlapping windows) the same way `tests/test_conv.py` does for `unfold2d`.

## 12. Diagnostics: making the graph's own structure explain itself

Sections 1–2 described `_prev` and `_op` as bookkeeping `backward()` uses internally. `minigrad/diagnostics.py` is what happens when that same bookkeeping is read *by the user* instead of only by `backward()` — three tools that exist only because this engine's graph is plain, inspectable Python objects, not a compiled trace. None would be nearly as direct to build on top of PyTorch's C++ autograd engine or a JAX-traced function.

**`explain_nan(tensor)`** answers a question every framework makes surprisingly hard to answer: *where, exactly, did this NaN first appear?* By the time a NaN reaches a loss value, it may have passed through dozens of operations, and the loss alone says nothing about which one introduced it. `explain_nan` reuses the exact same topological-sort traversal `backward()` uses to decide execution order (Section 2) — but walks it *forward* (parents before children, which is how `_topo_order` already builds the list) instead of in reverse, checking `np.isfinite(node.data)` at each node in turn. The first node whose data contains a NaN or Inf — while every node that fed into it was still finite — is the actual source, not just a downstream symptom. A small lookup table keyed by `_op` (`"log"`, `"/"`, `"exp"`, ...) then turns that into a specific, actionable hint ("log(x) is only defined for x > 0 — add a small epsilon, or use log_softmax instead of softmax().log()") rather than a bare stack of op names. When the bad values were already present in a leaf tensor — bad input data, not a bad operation — `explain_nan` says that explicitly too, which is a real and different failure mode worth distinguishing from an unstable op.

**`explain_gradient(fn, x)`** is `gradcheck` (Section: `minigrad.testing`) turned inside out. `gradcheck` already *proves* a gradient is correct, numerically, but says nothing about *why*. `explain_gradient` walks the same graph and, for every node on the path from `x` to `fn(x)`, looks up a short, human-readable statement of that op's local derivative rule (`tanh`: `d/dx tanh(x) = 1 - tanh(x)^2`; `matmul`: `d/dA(A@B) = dOut @ B^T`; and so on, for every op in Section 4's hand-derived and composed lists) and prints the chain in order. It then runs `gradcheck` itself and attaches the result as the derivation's proof: the chain of rules isn't being presented as "this is probably how the chain rule applies here" — it's the literal sequence of closures `Tensor.backward()` would call, with a finite-difference check confirming that sequence produces the actual, numerically verified derivative. Running it through a real `Conv2d` layer prints `unfold2d` as one of the steps, with its own rule ("scatter-adds each window's contribution back to every input position it overlapped") — the same explanation Section 11 gives in prose, generated automatically from the graph rather than hand-written for that one layer.

**`GradientDebugger`** takes the same idea one step further: instead of running all of `backward()`'s reversed-topological-order loop (Section 2) at once, it exposes that loop as something you can step through, one node at a time, by hand. `debugger.step()` advances the same `reversed(topo)` iteration `backward()` uses internally and calls exactly one node's `_backward()`, returning a `StepRecord` that snapshots the node's gradient before and after, which parents it fed, and whether its own data is already NaN/Inf. Because every step is a plain, inspectable mutation of `.grad` on ordinary Python objects, three things fall out that would need custom instrumentation in a compiled framework:

- **`undo()`** reverses exactly one step by restoring every parent's gradient to what `peek_grad` recorded immediately before that step ran, decrementing the pointer — true step-backward, not just "run it all again and stop earlier."
- **`step_until_magnitude_jump(factor)`** auto-advances until one step's outgoing gradient norm is more than `factor`× the previous step's, and returns that step — turning "where did my gradient explode" from a manual binary search into one call. `tests/test_diagnostics.py::test_debugger_step_until_magnitude_jump_finds_exp_explosion` confirms it lands on the actual `exp` node that caused a real explosion, not just some node at a similar depth.
- **`inject(tensor, new_grad)`** overwrites a not-yet-processed node's gradient before its `_backward()` runs, so the rest of the replay proceeds with the edited value — genuine "what if this gradient had been different?" without re-deriving anything by hand. It's guarded: calling it on a node whose turn has already passed raises `ValueError` naming `peek_next_node()` and `undo()` as the ways to get back to a safe point, rather than silently doing nothing (a bug caught during this feature's own testing, not a hypothetical — the first version let you inject into the *last-processed* node, whose contribution had already been pushed to its parents, so the injection had no visible effect at all).

## 13. Where the design intentionally stops

See [`LIMITATIONS.md`](../LIMITATIONS.md) for the full list. The short version: this architecture is optimized for **traceability** (you can read `_backward` and see exactly what it does) over performance (no operator fusion, no kernel compilation, no GPU) or production robustness (no distributed training, no mixed precision, no multi-process data loading). That trade-off is the entire point of an educational framework — see the main [`README.md`](../README.md) for the project's scope.
