import numpy as np
import pytest
from minigrad import (
    Tensor, Linear, Sequential, Tanh, mse_loss,
    SGD, Adam, RMSProp, AdamW, clip_grad_norm_,
    StepLR, CosineAnnealingLR, LinearWarmupLR,
)


def _fit_xor(optimizer_cls, **kwargs):
    rng = np.random.default_rng(0)
    model = Sequential(Linear(2, 8, seed=1), Tanh(), Linear(8, 1, seed=2))
    optimizer = optimizer_cls(model.parameters(), **kwargs)
    x = Tensor(rng.uniform(-1, 1, size=(64, 2)))
    y = Tensor((x.data[:, 0:1] * x.data[:, 1:2] > 0).astype(np.float64))
    losses = []
    for _ in range(150):
        optimizer.zero_grad()
        loss = mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


@pytest.mark.parametrize(
    "optimizer_cls, kwargs",
    [
        (SGD, dict(lr=0.1)),
        (SGD, dict(lr=0.1, momentum=0.9)),
        (Adam, dict(lr=0.05)),
        (RMSProp, dict(lr=0.01)),
        (RMSProp, dict(lr=0.01, momentum=0.9)),
        (AdamW, dict(lr=0.05, weight_decay=0.01)),
    ],
)
def test_optimizer_decreases_loss(optimizer_cls, kwargs):
    losses = _fit_xor(optimizer_cls, **kwargs)
    assert losses[-1] < losses[0] * 0.5, f"{optimizer_cls.__name__} did not reduce loss enough: {losses[0]} -> {losses[-1]}"


@pytest.mark.parametrize("bad_kwargs", [dict(lr=0.0), dict(lr=-1.0), dict(lr=0.1, momentum=1.0)])
def test_sgd_rejects_invalid_hyperparameters(bad_kwargs):
    model = Sequential(Linear(2, 2, seed=1))
    with pytest.raises(ValueError):
        SGD(model.parameters(), **bad_kwargs)


def test_adamw_decays_weights_even_with_zero_gradient():
    model = Sequential(Linear(2, 2, seed=1))
    optimizer = AdamW(model.parameters(), lr=0.1, weight_decay=0.5)
    weight_before = model.layers[0].weight.data.copy()
    for p in model.parameters():
        p.zero_grad()
    optimizer.step()
    weight_after = model.layers[0].weight.data
    assert not np.allclose(weight_before, weight_after), "decoupled weight decay should shrink weights regardless of gradient"
    np.testing.assert_allclose(weight_after, weight_before * (1 - 0.1 * 0.5), atol=1e-10)


def test_clip_grad_norm_caps_total_norm():
    model = Sequential(Linear(2, 4, seed=1))
    for p in model.parameters():
        p.zero_grad()
        p.grad += 50.0
    total_before = clip_grad_norm_(model.parameters(), max_norm=1.0)
    total_after = float(np.sqrt(sum(np.sum(p.grad ** 2) for p in model.parameters())))
    assert total_before > 1.0
    assert total_after == pytest.approx(1.0, rel=1e-6)


def test_clip_grad_norm_is_noop_when_already_under_budget():
    model = Sequential(Linear(2, 4, seed=1))
    for p in model.parameters():
        p.zero_grad()
        p.grad += 0.001
    grads_before = [p.grad.copy() for p in model.parameters()]
    clip_grad_norm_(model.parameters(), max_norm=100.0)
    for before, p in zip(grads_before, model.parameters()):
        np.testing.assert_allclose(before, p.grad)


def test_step_lr_decays_on_schedule():
    model = Sequential(Linear(2, 2, seed=1))
    optimizer = SGD(model.parameters(), lr=1.0)
    scheduler = StepLR(optimizer, step_size=2, gamma=0.5)
    lrs = []
    for _ in range(6):
        scheduler.step()
        lrs.append(optimizer.lr)
    assert lrs == [1.0, 0.5, 0.5, 0.25, 0.25, 0.125]


def test_cosine_annealing_reaches_eta_min_and_holds():
    model = Sequential(Linear(2, 2, seed=1))
    optimizer = SGD(model.parameters(), lr=1.0)
    scheduler = CosineAnnealingLR(optimizer, t_max=10, eta_min=0.1)
    for _ in range(10):
        scheduler.step()
    assert optimizer.lr == pytest.approx(0.1, abs=1e-9)
    scheduler.step()
    assert optimizer.lr == pytest.approx(0.1, abs=1e-9)


@pytest.mark.parametrize(
    "optimizer_cls, kwargs",
    [
        (SGD, dict(lr=0.1, momentum=0.9)),
        (Adam, dict(lr=0.01)),
        (RMSProp, dict(lr=0.01, momentum=0.5)),
        (AdamW, dict(lr=0.01, weight_decay=0.1)),
    ],
)
def test_optimizer_state_dict_round_trip(optimizer_cls, kwargs):
    model = Sequential(Linear(3, 4, seed=1))
    optimizer = optimizer_cls(model.parameters(), **kwargs)
    for _ in range(5):
        optimizer.zero_grad()
        loss = (model(Tensor(np.random.randn(2, 3))) ** 2).sum()
        loss.backward()
        optimizer.step()
    state = optimizer.state_dict()

    model2 = Sequential(Linear(3, 4, seed=99))
    optimizer2 = optimizer_cls(model2.parameters(), **kwargs)
    optimizer2.load_state_dict(state)
    for key, value in state.items():
        np.testing.assert_allclose(optimizer2.state_dict()[key], value)
    assert optimizer2.lr == optimizer.lr


def test_resumed_training_matches_uninterrupted_training_exactly(tmp_path):
    from minigrad import save_training_state, load_training_state

    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(100, 2))
    y = ((x[:, 0] * x[:, 1]) > 0).astype(np.float64).reshape(-1, 1)

    def build():
        model = Sequential(Linear(2, 8, seed=1), Tanh(), Linear(8, 1, seed=2))
        return model, Adam(model.parameters(), lr=0.05)

    model_a, opt_a = build()
    losses_a = []
    for _ in range(20):
        opt_a.zero_grad()
        loss = mse_loss(model_a(Tensor(x)), Tensor(y))
        loss.backward()
        opt_a.step()
        losses_a.append(loss.item())

    model_b, opt_b = build()
    losses_b = []
    for _ in range(10):
        opt_b.zero_grad()
        loss = mse_loss(model_b(Tensor(x)), Tensor(y))
        loss.backward()
        opt_b.step()
        losses_b.append(loss.item())

    path = tmp_path / "resume.npz"
    save_training_state(model_b, opt_b, path, epoch=10)

    model_c, opt_c = build()
    metadata = load_training_state(model_c, opt_c, path)
    assert int(metadata["epoch"]) == 10
    for _ in range(10):
        opt_c.zero_grad()
        loss = mse_loss(model_c(Tensor(x)), Tensor(y))
        loss.backward()
        opt_c.step()
        losses_b.append(loss.item())

    np.testing.assert_allclose(losses_a, losses_b, atol=1e-8)


def test_linear_warmup_ramps_then_holds():
    model = Sequential(Linear(2, 2, seed=1))
    optimizer = SGD(model.parameters(), lr=2.0)
    scheduler = LinearWarmupLR(optimizer, warmup_steps=4)
    lrs = []
    for _ in range(6):
        scheduler.step()
        lrs.append(optimizer.lr)
    assert lrs == [0.5, 1.0, 1.5, 2.0, 2.0, 2.0]


@pytest.mark.parametrize(
    "scheduler_cls, kwargs",
    [
        (StepLR, dict(step_size=2, gamma=0.5)),
        (CosineAnnealingLR, dict(t_max=10, eta_min=0.1)),
        (LinearWarmupLR, dict(warmup_steps=4)),
    ],
)
def test_scheduler_state_dict_round_trip_matches_continued_stepping(scheduler_cls, kwargs):
    model_a = Sequential(Linear(2, 2, seed=1))
    optimizer_a = SGD(model_a.parameters(), lr=1.0)
    scheduler_a = scheduler_cls(optimizer_a, **kwargs)
    for _ in range(5):
        scheduler_a.step()
    state = scheduler_a.state_dict()

    model_b = Sequential(Linear(2, 2, seed=2))
    optimizer_b = SGD(model_b.parameters(), lr=1.0)
    scheduler_b = scheduler_cls(optimizer_b, **kwargs)
    scheduler_b.load_state_dict(state)
    assert scheduler_b.last_epoch == scheduler_a.last_epoch
    assert optimizer_b.lr == pytest.approx(optimizer_a.lr)

    for _ in range(4):
        scheduler_a.step()
        scheduler_b.step()
    assert optimizer_b.lr == pytest.approx(optimizer_a.lr)


def test_resumed_training_with_scheduler_matches_uninterrupted_training_exactly(tmp_path):
    from minigrad import save_training_state, load_training_state

    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(100, 2))
    y = ((x[:, 0] * x[:, 1]) > 0).astype(np.float64).reshape(-1, 1)

    def build():
        model = Sequential(Linear(2, 8, seed=1), Tanh(), Linear(8, 1, seed=2))
        optimizer = SGD(model.parameters(), lr=0.5)
        scheduler = StepLR(optimizer, step_size=5, gamma=0.7)
        return model, optimizer, scheduler

    def run(model, optimizer, scheduler, num_epochs, losses):
        for _ in range(num_epochs):
            optimizer.zero_grad()
            loss = mse_loss(model(Tensor(x)), Tensor(y))
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

    model_a, opt_a, sched_a = build()
    losses_a = []
    run(model_a, opt_a, sched_a, 20, losses_a)

    model_b, opt_b, sched_b = build()
    losses_b = []
    run(model_b, opt_b, sched_b, 10, losses_b)

    path = tmp_path / "resume_with_scheduler.npz"
    save_training_state(model_b, opt_b, path, scheduler=sched_b, epoch=10)

    model_c, opt_c, sched_c = build()
    metadata = load_training_state(model_c, opt_c, path, scheduler=sched_c)
    assert int(metadata["epoch"]) == 10
    assert opt_c.lr == pytest.approx(opt_b.lr)
    assert sched_c.last_epoch == sched_b.last_epoch
    run(model_c, opt_c, sched_c, 10, losses_b)

    np.testing.assert_allclose(losses_a, losses_b, atol=1e-8)


def test_load_training_state_with_scheduler_requires_saved_scheduler_state(tmp_path):
    from minigrad import save_training_state, load_training_state

    model = Sequential(Linear(2, 2, seed=1))
    optimizer = SGD(model.parameters(), lr=0.1)
    path = tmp_path / "no_scheduler.npz"
    save_training_state(model, optimizer, path, epoch=1)

    model2 = Sequential(Linear(2, 2, seed=2))
    optimizer2 = SGD(model2.parameters(), lr=0.1)
    scheduler2 = StepLR(optimizer2, step_size=2, gamma=0.5)
    with pytest.raises(ValueError):
        load_training_state(model2, optimizer2, path, scheduler=scheduler2)
