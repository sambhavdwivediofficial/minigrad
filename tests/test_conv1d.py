import numpy as np
import pytest
from minigrad import (
    Tensor, gradcheck, gradcheck_multi,
    Conv1d, MaxPool1d, AvgPool1d, pad1d,
    Sequential, ReLU, Flatten, Linear,
)


@pytest.mark.parametrize("kernel_size, stride", [(2, 1), (3, 1), (2, 2), (3, 2), (3, 3)])
def test_unfold1d_matches_manual_sliding_window(kernel_size, stride):
    x_data = np.random.default_rng(0).standard_normal((2, 3, 11))
    x = Tensor(x_data)
    windows = x.unfold1d(kernel_size, stride=stride)
    l_out = (11 - kernel_size) // stride + 1
    assert windows.shape == (2, 3, l_out, kernel_size)
    manual = np.zeros(windows.shape)
    for i in range(l_out):
        manual[:, :, i] = x_data[:, :, i * stride : i * stride + kernel_size]
    np.testing.assert_allclose(windows.data, manual)


@pytest.mark.parametrize("kernel_size, stride", [(2, 1), (3, 1), (2, 2), (3, 2)])
def test_unfold1d_gradcheck(kernel_size, stride):
    x = Tensor(np.random.default_rng(1).standard_normal((2, 2, 9)), requires_grad=True)
    assert gradcheck(lambda t: (t.unfold1d(kernel_size, stride=stride) ** 2).sum(), x).passed


def test_unfold1d_is_safe_on_non_contiguous_input():
    x = Tensor(np.asfortranarray(np.random.default_rng(2).standard_normal((2, 3, 9))), requires_grad=True)
    windows = x.unfold1d(3, stride=1)
    manual = np.zeros((2, 3, 7, 3))
    for i in range(7):
        manual[:, :, i] = x.data[:, :, i : i + 3]
    np.testing.assert_allclose(windows.data, manual)
    assert gradcheck(lambda t: (t.unfold1d(3, stride=1) ** 2).sum(), x).passed


def test_unfold1d_rejects_non_3d_input():
    with pytest.raises(ValueError):
        Tensor(np.random.randn(5, 5)).unfold1d(2)


def test_unfold1d_rejects_oversized_kernel():
    with pytest.raises(ValueError):
        Tensor(np.random.randn(1, 1, 5)).unfold1d(10)


@pytest.mark.parametrize("kernel_size, stride", [(2, 1), (3, 1), (2, 2), (3, 2)])
def test_unfold1d_second_derivative_matches_numpy_mode_backward(kernel_size, stride):
    def numpy_mode_grad(xv):
        xt = Tensor(xv, requires_grad=True)
        (xt.unfold1d(kernel_size, stride=stride) ** 3).sum().backward()
        return xt.grad.copy()

    x = Tensor(np.random.default_rng(5).standard_normal((1, 1, 9)), requires_grad=True)
    first = (x.unfold1d(kernel_size, stride=stride) ** 3).sum()
    first.backward(create_graph=True)
    assert isinstance(x.grad, Tensor)
    np.testing.assert_allclose(x.grad.data, numpy_mode_grad(x.data), atol=1e-8)


def test_unfold1d_second_derivative_matches_independent_finite_difference_with_overlap():
    kernel_size, stride = 3, 1

    def grad_at(xv):
        xt = Tensor(xv, requires_grad=True)
        (xt.unfold1d(kernel_size, stride=stride) ** 3).sum().backward()
        return xt.grad.copy()

    x0 = np.random.default_rng(6).standard_normal((1, 1, 7))
    x = Tensor(x0, requires_grad=True)
    first = (x.unfold1d(kernel_size, stride=stride) ** 3).sum()
    first.backward(create_graph=True)
    first_grad = x.grad
    x.grad = None
    first_grad.sum().backward()
    analytic_second = x.grad.copy()

    eps = 1e-4
    for _ in range(5):
        idx = tuple(np.random.default_rng(7).integers(0, s) for s in x0.shape)
        xp, xm = x0.copy(), x0.copy()
        xp[idx] += eps
        xm[idx] -= eps
        numeric = (grad_at(xp)[idx] - grad_at(xm)[idx]) / (2 * eps)
        assert abs(numeric - analytic_second[idx]) < 1e-2


def test_conv1d_second_derivative_is_finite_through_weight_and_input():
    conv = Conv1d(2, 3, kernel_size=3, stride=1, padding=1, seed=0)
    x = Tensor(np.random.default_rng(8).standard_normal((2, 2, 10)), requires_grad=True)
    loss = (conv(x) ** 2).sum()
    loss.backward(create_graph=True)
    assert isinstance(conv.weight.grad, Tensor)
    assert isinstance(x.grad, Tensor)

    weight_scalar = (conv.weight.grad ** 2).sum()
    conv.weight.grad = None
    weight_scalar.backward()
    assert np.all(np.isfinite(conv.weight.grad))


@pytest.mark.parametrize("pool_cls", [MaxPool1d, AvgPool1d])
def test_pooling1d_second_derivative_is_finite_with_overlapping_windows(pool_cls):
    pool = pool_cls(2, stride=1)
    x = Tensor(np.random.default_rng(9).standard_normal((1, 2, 8)), requires_grad=True)
    out = (pool(x) ** 2).sum()
    out.backward(create_graph=True)
    assert isinstance(x.grad, Tensor)
    scalar = (x.grad ** 2).sum()
    x.grad = None
    scalar.backward()
    assert np.all(np.isfinite(x.grad))


def test_conv1d_matches_reference_loop_implementation():
    from minigrad import stack as _stack

    def reference_conv1d(conv, x):
        N, C, L = x.shape
        k, s = conv.kernel_size, conv.stride
        l_out = (L - k) // s + 1
        patches = []
        for i in range(l_out):
            patch = x[:, :, i * s : i * s + k]
            patches.append(patch.reshape(N, C * k))
        col = _stack(patches, axis=1)
        weight_flat = conv.weight.reshape(conv.out_channels, C * k).transpose(1, 0)
        out_flat = col @ weight_flat
        return out_flat.transpose(0, 2, 1) + conv.bias

    conv = Conv1d(3, 4, kernel_size=3, stride=1, padding=0, seed=0)
    x = Tensor(np.random.default_rng(3).standard_normal((2, 3, 12)))
    fast_out = conv(x)
    reference_out = reference_conv1d(conv, x)
    np.testing.assert_allclose(fast_out.data, reference_out.data, atol=1e-8)


def test_pad1d_shape_and_gradcheck():
    x = Tensor(np.random.randn(2, 3, 7), requires_grad=True)
    out = pad1d(x, 2)
    assert out.shape == (2, 3, 11)
    assert gradcheck(lambda t: (pad1d(t, 2) ** 2).sum(), x).passed


def test_pad1d_zero_padding_is_identity():
    x = Tensor(np.random.randn(2, 3, 6))
    out = pad1d(x, 0)
    np.testing.assert_allclose(out.data, x.data)


@pytest.mark.parametrize(
    "in_ch, out_ch, kernel, stride, padding, length",
    [
        (3, 4, 3, 1, 1, 10),
        (3, 4, 3, 2, 1, 11),
        (1, 2, 5, 1, 0, 9),
    ],
)
def test_conv1d_output_shape(in_ch, out_ch, kernel, stride, padding, length):
    conv = Conv1d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=padding, seed=0)
    x = Tensor(np.random.randn(2, in_ch, length))
    out = conv(x)
    expected_l = (length + 2 * padding - kernel) // stride + 1
    assert out.shape == (2, out_ch, expected_l)


def test_conv1d_gradcheck_all_inputs():
    def forward(x, w, b):
        conv = Conv1d(2, 3, kernel_size=3, stride=1, padding=1, seed=0)
        conv.weight = w
        conv.bias = b
        return (conv(x) ** 2).sum()

    rng = np.random.default_rng(0)
    x = Tensor(rng.standard_normal((2, 2, 7)), requires_grad=True)
    w = Tensor(rng.standard_normal((3, 2, 3)) * 0.1, requires_grad=True)
    b = Tensor(np.zeros((1, 3, 1)), requires_grad=True)
    results = gradcheck_multi(forward, [x, w, b], rtol=3e-3)
    assert all(r.passed for r in results), results


def test_conv1d_rejects_invalid_hyperparameters():
    with pytest.raises(ValueError):
        Conv1d(0, 4, kernel_size=3)
    with pytest.raises(ValueError):
        Conv1d(3, 4, kernel_size=3, stride=0)
    with pytest.raises(ValueError):
        Conv1d(3, 4, kernel_size=3, padding=-1)


def test_maxpool1d_matches_manual_max():
    x_data = np.array([[[1.0, 2.0, 5.0, 6.0, 3.0, 4.0]]])
    x = Tensor(x_data)
    out = MaxPool1d(2)(x)
    expected = np.array([[[2.0, 6.0, 4.0]]])
    np.testing.assert_allclose(out.data, expected)


def test_maxpool1d_gradcheck():
    x = Tensor(np.random.randn(2, 3, 10), requires_grad=True)
    assert gradcheck(lambda t: (MaxPool1d(2)(t) ** 2).sum(), x).passed


def test_avgpool1d_matches_manual_mean():
    x_data = np.array([[[1.0, 2.0, 5.0, 6.0, 3.0, 4.0]]])
    x = Tensor(x_data)
    out = AvgPool1d(2)(x)
    expected = np.array([[[1.5, 5.5, 3.5]]])
    np.testing.assert_allclose(out.data, expected)


def test_avgpool1d_gradcheck():
    x = Tensor(np.random.randn(2, 3, 10), requires_grad=True)
    assert gradcheck(lambda t: (AvgPool1d(2)(t) ** 2).sum(), x).passed


def test_tiny_1d_cnn_end_to_end_forward_shape():
    model = Sequential(
        Conv1d(1, 4, kernel_size=3, padding=1, seed=1),
        ReLU(),
        MaxPool1d(2),
        Conv1d(4, 8, kernel_size=3, padding=1, seed=2),
        ReLU(),
        MaxPool1d(2),
        Flatten(),
        Linear(8 * 4, 3, seed=3),
    )
    x = Tensor(np.random.randn(5, 1, 16))
    out = model(x)
    assert out.shape == (5, 3)
