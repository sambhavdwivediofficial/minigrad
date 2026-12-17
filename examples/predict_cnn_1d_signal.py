from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from minigrad import Tensor, Conv1d, MaxPool1d, ReLU, Flatten, Linear, Sequential, load_checkpoint
from cnn_1d_signal_classification import CLASS_NAMES, make_waveform, build_model


def parse_args():
    parser = ArgumentParser(prog="predict_cnn_1d_signal")
    parser.add_argument("--true-class", choices=CLASS_NAMES, default=None, help="generate this waveform instead of a random one")
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/cnn_1d_signal_model.npz"))
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}. Run examples/cnn_1d_signal_classification.py first.")
    return args


def main():
    args = parse_args()
    model = build_model(args.length)
    load_checkpoint(model, args.checkpoint)
    model.eval()

    rng = np.random.default_rng(args.seed)
    label_index = CLASS_NAMES.index(args.true_class) if args.true_class else int(rng.integers(0, len(CLASS_NAMES)))
    signal = make_waveform(label_index, args.length, rng)
    signal = signal + rng.normal(0.0, args.noise, size=signal.shape)

    logits = model(Tensor(signal.reshape(1, 1, args.length)))
    probabilities = logits.softmax(axis=-1).data[0]
    predicted_index = int(logits.data[0].argmax())

    print(f"True waveform: {CLASS_NAMES[label_index]}")
    for class_name, probability in zip(CLASS_NAMES, probabilities):
        print(f"  {class_name:9s}: probability {probability:.4f}")
    print(f"Predicted waveform: {CLASS_NAMES[predicted_index]}")
    print(f"Correct: {predicted_index == label_index}")


if __name__ == "__main__":
    main()
