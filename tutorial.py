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
    """Construct the line classification CNN."""
    kernel1 = cnnt.SobelFeldman(3, direction="x")
    kernel2 = cnnt.SobelFeldman(3, direction="y")
    kernel3 = cnnt.Binomial(3)
    filter1 = cnnt.Filter(C_in=3, kernels=[kernel1]*3)
    filter2 = cnnt.Filter(C_in=3, kernels=[kernel2, kernel2, kernel2])
    filter3 = cnnt.Filter(C_in=3, kernels=[kernel3 for _ in range(3)])
    filter_bank = cnnt.FilterBank(C_out=3, filters=[filter1, filter2, filter3])
    return cnnt.Network(
        cnnt.Conv(C_in=3, C_out=3, filter_bank=filter_bank),
        cnnt.ReLu(),
        cnnt.MaxPool(),
        cnnt.Conv(C_in=3, C_out=3, filter_bank=filter_bank),
        cnnt.ReLu(),
        cnnt.GlobalAveragePool(),
        cnnt.FC(C_in=3, C_out=2, seed=51),
    )


def build_model_color_shape()->cnnt.Network:
    """Construct the color shape classification CNN."""
    rng = np.random.default_rng(50)
    filters1 = [
        cnnt.Filter(C_in=3, kernels=[
            cnnt.RandKernel(K=3, C_in=3, seed=int(rng.integers(0, 2**32)))
            for _ in range(3)
        ])
        for _ in range(6)
    ]
    filters2 = [
        cnnt.Filter(C_in=6, kernels=[
            cnnt.RandKernel(K=3, C_in=6, seed=int(rng.integers(0, 2**32)))
            for _ in range(6)
        ])
        for _ in range(6)
    ]
    filters3 = [
        cnnt.Filter(C_in=6, kernels=[
            cnnt.RandKernel(K=3, C_in=6, seed=int(rng.integers(0, 2**32)))
            for _ in range(6)
        ])
        for _ in range(12)
    ]
    return cnnt.Network(
        cnnt.Conv(C_in=3, C_out=6, filter_bank=cnnt.FilterBank(C_out=6, filters=filters1)),
        cnnt.ReLu(),
        cnnt.MeanPool(K=2),
        cnnt.Conv(C_in=6, C_out=6, filter_bank=cnnt.FilterBank(C_out=6, filters=filters2)),
        cnnt.GELu(),
        cnnt.MeanPool(K=2),
        cnnt.Conv(C_in=6, C_out=12, filter_bank=cnnt.FilterBank(C_out=12, filters=filters3)),
        cnnt.ReLu(),
        cnnt.GlobalAveragePool(),
        cnnt.FC(C_in=12, C_out=3, seed=51),
    )


def train_model(dataset_type: str, num_epoch: int)->None:
    """Load the selected dataset, train its CNN, and save its weights."""
    dataset_dir = DATASET_DIR if dataset_type == "line" else COLOR_SHAPE_DIR
    weights_dir = OUTPUT_DIR / f"{dataset_type}_cnn"
    model = build_model_line() if dataset_type == "line" else build_model_color_shape()
    cnnt.TrainClassification(
        model=model,
        dataset_dir=dataset_dir,
        dataloader=cnnt.COCODataLoader,
        num_epochs=num_epoch,
        learning_rate=0.1,
        weight_decay=0.001,
        batch_size=64,
        seed=50,
        out_dir=weights_dir,
    )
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
    test_loader = cnnt.COCODataLoader(dataset_dir, split="test", batch_size=32, shuffle=False)
    loss_function = cnnt.CrossEntropyLoss()
    model.eval()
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
