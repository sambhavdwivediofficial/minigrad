from __future__ import annotations

from typing import Callable, Sequence, Union
import numpy as np
from .tensor import Tensor


def grad(output: Tensor, inputs: Union[Tensor, Sequence[Tensor]], create_graph: bool = False):
    single = isinstance(inputs, Tensor)
    input_list = [inputs] if single else list(inputs)
    for t in input_list:
        if not t.requires_grad:
            raise ValueError("every tensor in `inputs` must have requires_grad=True")
        t.grad = None
    if output.data.size != 1:
        raise ValueError("grad() requires a scalar `output` Tensor")
    output.backward(create_graph=create_graph)
    results = [t.grad for t in input_list]
    return results[0] if single else results


def _as_tensor_list(x: Union[Tensor, Sequence[Tensor]]):
    single = isinstance(x, Tensor)
    tensors = [x] if single else list(x)
    if not tensors:
        raise ValueError("x must contain at least one Tensor")
    if single and tensors[0].data.ndim != 1:
        raise ValueError(
            "a single Tensor passed as x must be 1-D; pass a list/tuple of Tensors "
            "(any shapes, any rank) for multi-tensor or higher-rank support"
        )
    return single, tensors


def _flatten_arrays(arrays) -> np.ndarray:
    return np.concatenate([np.asarray(a, dtype=np.float64).reshape(-1) for a in arrays])


def _unflatten(flat: np.ndarray, shapes) -> list:
    parts = []
    offset = 0
    for shape in shapes:
        size = int(np.prod(shape)) if shape else 1
        parts.append(flat[offset : offset + size].reshape(shape))
        offset += size
    return parts


def hvp(fn: Callable, x: Union[Tensor, Sequence[Tensor]], v):
    single, tensors = _as_tensor_list(x)
    v_list = [v] if single else list(v)
    if len(v_list) != len(tensors):
        raise ValueError("v must have the same structure (length) as x")
    for vi, t in zip(v_list, tensors):
        vi_arr = np.asarray(vi, dtype=np.float64)
        if vi_arr.shape != t.data.shape:
            raise ValueError(f"v shape {vi_arr.shape} must match corresponding x shape {t.data.shape}")

    xt_list = [Tensor(t.data.copy(), requires_grad=True) for t in tensors]
    output = fn(xt_list[0]) if single else fn(xt_list)
    if output.data.size != 1:
        raise ValueError("fn(x) must return a scalar Tensor")
    output.backward(create_graph=True)

    directional = None
    for xt, vi in zip(xt_list, v_list):
        term = (xt.grad * Tensor(np.asarray(vi, dtype=np.float64))).sum()
        directional = term if directional is None else directional + term
        xt.grad = None
    directional.backward()

    results = [xt.grad.copy() for xt in xt_list]
    return results[0] if single else results


def hessian(fn: Callable, x: Union[Tensor, Sequence[Tensor]]) -> np.ndarray:
    single, tensors = _as_tensor_list(x)
    shapes = [t.data.shape for t in tensors]
    sizes = [int(np.prod(s)) if s else 1 for s in shapes]
    n = sum(sizes)
    rows = np.zeros((n, n))
    for i in range(n):
        flat_v = np.zeros(n)
        flat_v[i] = 1.0
        v_parts = _unflatten(flat_v, shapes)
        hv = hvp(fn, x, v_parts[0] if single else v_parts)
        hv_parts = [hv] if single else hv
        rows[i] = _flatten_arrays(hv_parts)
    return rows


def newton_step(fn: Callable, x: Union[Tensor, Sequence[Tensor]], damping: float = 1e-6):
    single, tensors = _as_tensor_list(x)
    shapes = [t.data.shape for t in tensors]

    xt_list = [Tensor(t.data.copy(), requires_grad=True) for t in tensors]
    output = fn(xt_list[0]) if single else fn(xt_list)
    if output.data.size != 1:
        raise ValueError("fn(x) must return a scalar Tensor")
    output.backward(create_graph=True)
    flat_grad = _flatten_arrays([xt.grad.data for xt in xt_list])

    hess = hessian(fn, x)
    hess = hess + damping * np.eye(hess.shape[0])
    flat_step = np.linalg.solve(hess, flat_grad)
    step_parts = _unflatten(flat_step, shapes)

    results = [t.data - s for t, s in zip(tensors, step_parts)]
    return results[0] if single else results
