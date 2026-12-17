from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from minigrad import (
    Conv1d, MaxPool1d, ReLU, Flatten, Linear, Sequential,
    Adam, softmax_cross_entropy,
    TensorDataset, DataLoader, Trainer, EarlyStopping, multiclass_accuracy,
)

CLASS_NAMES = ["sine", "square", "sawtooth"]


def make_waveform(label, length, rng):
    t = np.linspace(0.0, 4 * np.pi, length)
    freq = rng.uniform(0.8, 1.2)
    phase = rng.uniform(0.0, 2 * np.pi)
    if label == 0:
        return np.sin(freq * t + phase)
    if label == 1:
        return np.sign(np.sin(freq * t + phase))
    return 2.0 * (((freq * t + phase) / (2 * np.pi)) % 1.0) - 1.0


def make_dataset(size, length, noise, seed):
    rng = np.random.default_rng(seed)
    signals = np.zeros((size, 1, length), dtype=np.float64)
    labels = np.zeros(size, dtype=np.int64)
    for i in range(size):
        label = rng.integers(0, len(CLASS_NAMES))
        signal = make_waveform(label, length, rng)
        signal = signal + rng.normal(0.0, noise, size=signal.shape)
        signals[i, 0] = signal
        labels[i] = label
    return signals, labels


def build_model(length):
    return Sequential(
        Conv1d(1, 8, kernel_size=5, padding=2, seed=1),
        ReLU(),
        MaxPool1d(2),
        Conv1d(8, 16, kernel_size=5, padding=2, seed=2),
        ReLU(),
        MaxPool1d(2),
        Flatten(),
        Linear(16 * (length // 4), 32, seed=3),
        ReLU(),
        Linear(32, len(CLASS_NAMES), seed=4),
    )


def parse_args():
    parser = ArgumentParser(prog="cnn_1d_signal_classification")
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--train-size", type=int, default=1200)
    parser.add_argument("--val-size", type=int, default=300)
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/cnn_1d_signal_model.npz"))
    args = parser.parse_args()
    if args.length % 4 != 0:
        parser.error("--length must be divisible by 4 (two MaxPool1d(2) layers halve it twice)")
    return args


def main():
    args = parse_args()
    x_train, y_train = make_dataset(args.train_size, args.length, args.noise, args.seed)
    x_val, y_val = make_dataset(args.val_size, args.length, args.noise, args.seed + 1)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True, seed=args.seed)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=64)

    model = build_model(args.length)
    optimizer = Adam(model.parameters(), lr=args.lr)

    def loss_fn(predictions, targets):
        return softmax_cross_entropy(predictions, targets.astype(np.int64))

    def acc_fn(predictions, targets):
        return multiclass_accuracy(predictions, targets.astype(np.int64))

    trainer = Trainer(model, optimizer, loss_fn, metric_fns={"acc": acc_fn})
    history = trainer.fit(
        train_loader, val_loader,
        epochs=args.epochs,
        early_stopping=EarlyStopping(patience=8),
        checkpoint_path=args.checkpoint,
        verbose_every=5,
    )

    print(f"Classes: {CLASS_NAMES}")
    print(f"Final validation accuracy: {history.val_metrics[-1]['acc']:.4f}")
    print(f"Saved model parameters to {args.checkpoint}")


if __name__ == "__main__":
    main()
