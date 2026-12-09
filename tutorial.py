"""Generate example datasets and train a small CNN on line images."""

import argparse
from pathlib import Path

import numpy as np

import CNNTutorial as cnnt


DATASET_DIR = Path(__file__).resolve().parent / "LineDataset"
COLOR_SHAPE_DIR = Path(__file__).resolve().parent / "ColorShapeDataset"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def generate_dataset(dataset_type: str)->None:
    """Create the selected dataset beside this script."""
    # A worked example from "Foundation of Computer Vision" (EC500 textbook), Chapter 24.5.1
    if dataset_type == "line":
        dataset_dir = cnnt.LineDataset(DATASET_DIR, seed=50)
    else:
    # An example from EC500 homwork 5
        dataset_dir = cnnt.ColorShapeDataset(
            COLOR_SHAPE_DIR, n_samples=2000, n_test_samples=100, seed=50,
        )
    print(f"Dataset: {dataset_dir}")


def build_model_line()->cnnt.Network:

    # job 1: build a model which classify vertical and horizontal lines in Line Dataset
    model = None
    # job 1 ends

    return model


def build_model_color_shape()->cnnt.Network:

    # job 1: build a model which classify 3 different shapes in ColorShape dataset
    model = None
    # job 1 ends
    return 

def train_model(dataset_type: str, num_epoch: int)->None:
    """Load the selected dataset, train its CNN, and save its weights."""
    dataset_dir = DATASET_DIR if dataset_type == "line" else COLOR_SHAPE_DIR
    weights_dir = OUTPUT_DIR / f"{dataset_type}_cnn"
    model = build_model_line() if dataset_type == "line" else build_model_color_shape()
    # job 2: train the model. starts

    # job 2 ends
    print(f"Weights: {weights_dir / 'model_weights.npz'}")


def test_model(dataset_type: str)->None:
    """Reload selected dataset weights and evaluate its test split."""
    dataset_dir = DATASET_DIR if dataset_type == "line" else COLOR_SHAPE_DIR
    weights_dir = OUTPUT_DIR / f"{dataset_type}_cnn"
    model = build_model_line() if dataset_type == "line" else build_model_color_shape()
    with np.load(weights_dir / "model_weights.npz") as weights:
        for index, layer in enumerate(model.expand_layers()):
            for name in ("w", "b"):
                if hasattr(layer, name):
                    setattr(layer, name, weights[f"layer_{index}_{name}"].copy())

    # job 3: choose loss function and test dataset
    test_loader = None
    loss_function = None
    # job 3 ends

    correct = 0
    total = 0
    total_loss = 0.0
    for images, labels in test_loader:
        logits = model(images)
        predictions = np.argmin(logits, axis=1)
        correct += int(np.count_nonzero(predictions == labels))
        total += len(labels)
        total_loss += loss_function(logits, labels) * len(labels)
    print(f"Test loss: {total_loss / total:.6f} | Test accuracy: {correct / total:.2%} ({correct}/{total})")


def main()->None:
    parser = argparse.ArgumentParser(description="Generate a dataset or run its CNN tutorial.")
    parser.add_argument(
        "--job_num", type=int, choices=(1, 2, 3), required=True,
    )
    parser.add_argument(
        "--type_dataset", choices=("line", "color_shape"), required=True,
    )
    parser.add_argument(
        "--num_epoch", type=int, default=20,
    )
    args = parser.parse_args()
    if args.job_num == 1:
        generate_dataset(args.type_dataset)
    if args.job_num == 2:
        train_model(args.type_dataset, args.num_epoch)
    if args.job_num ==3:
        test_model(args.type_dataset)

if __name__ == "__main__":
    main()
