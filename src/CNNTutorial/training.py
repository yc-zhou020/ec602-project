"""Mini-batch training for NumPy classification networks."""

from pathlib import Path

import numpy as np

from .data_loader import COCODataLoader
from .error_message_template import format_type_error, format_value_error
from .layers import Layer, Network
from .loss_function import CrossEntropyLoss, LossFunction


class TrainClassification:
    """Train a model which is designed for classification."""

    def __init__(
        self,
        model: Network,
        dataset_dir: str | Path,
        *,
        dataloader: type = COCODataLoader,
        num_epochs: int = 5,
        learning_rate: float = 0.5,
        weight_decay: float = 0.001,
        loss_function: LossFunction | None = None,
        validation_fraction: float = 0.2,
        batch_size: int = 32,
        shuffle: bool = True,
        seed: int | None = None,
        label_field: str = "category_id",
        freeze: Layer | list[Layer] | tuple[Layer, ...] | None = None,
        out_dir: str | Path | None = None,
    )->None:
        if not isinstance(model, Network):
            raise TypeError(format_type_error("model", model, "a Network"))
        if not isinstance(dataloader, type):
            raise TypeError(format_type_error("dataloader", dataloader, "a loader class"))
        selected_loss = CrossEntropyLoss() if loss_function is None else loss_function
        if not isinstance(selected_loss, LossFunction):
            raise TypeError(format_type_error("loss_function", selected_loss, "a LossFunction instance"))
        if isinstance(num_epochs, bool) or num_epochs < 1:
            raise ValueError(format_value_error("num_epochs", num_epochs, "a positive integer"))
        if learning_rate <= 0:
            raise ValueError(format_value_error("learning_rate", learning_rate, "a positive number"))
        if weight_decay < 0:
            raise ValueError(format_value_error("weight_decay", weight_decay, "a non-negative number"))

        self.model = model
        self.dataset_dir = dataset_dir
        self.dataloader = dataloader
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.loss_function = selected_loss
        self.validation_fraction = validation_fraction
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.label_field = label_field
        self.freeze = freeze
        self.out_dir = out_dir

        train_loader = self.dataloader(
            self.dataset_dir, "train", validation_fraction=self.validation_fraction,
            batch_size=self.batch_size, shuffle=self.shuffle, seed=self.seed,
            label_field=self.label_field, encode_labels=True,
        )
        validation_loader = self.dataloader(
            self.dataset_dir, "validation", validation_fraction=self.validation_fraction,
            batch_size=self.batch_size, shuffle=False, seed=self.seed,
            label_field=self.label_field, encode_labels=True,
        )
        layers = list(self.model.expand_layers())
        frozen_layers: set[int] = set()
        if self.freeze is not None:
            selected = (self.freeze,) if isinstance(self.freeze, Layer) else self.freeze
            for layer in selected:
                children = layer.expand_layers() if isinstance(layer, Network) else (layer,)
                frozen_layers.update(id(child) for child in children)

        history: dict[str, list[float]] = {
            "loss": [], "accuracy": [], "validation_loss": [], "validation_accuracy": [],
        }
        for epoch in range(1, self.num_epochs + 1):
            for split, loader in (("train", train_loader), ("validation", validation_loader)):
                if split == "train":
                    self.model.train()
                else:
                    self.model.eval()
                total_loss = 0.0
                correct = 0
                count = 0
                for inputs, targets in loader:
                    outputs = self.model(inputs)
                    loss = self.loss_function(outputs, targets)
                    batch_count = len(targets)
                    total_loss += loss * batch_count
                    correct += int(np.count_nonzero(np.argmin(outputs, axis=1) == targets))
                    count += batch_count
                    if split == "train":
                        grad = np.asarray(self.loss_function.backward())
                        for layer in reversed(layers):
                            grad = layer.backward(grad)
                        for layer in layers:
                            if id(layer) not in frozen_layers:
                                layer.step(
                                    learning_rate=self.learning_rate,
                                    weight_decay=self.weight_decay,
                                )
                prefix = "" if split == "train" else f"{split}_"
                history.setdefault(f"{prefix}loss", []).append(total_loss / count)
                history.setdefault(f"{prefix}accuracy", []).append(correct / count)
            print(
                f"Epoch {epoch}/{self.num_epochs} | Training loss: {history['loss'][-1]:.6f}"
                f" | Validation loss: {history['validation_loss'][-1]:.6f}"
                f" | Validation accuracy: {history['validation_accuracy'][-1]:.2%}"
            )

        self.model.train()
        if self.out_dir is not None:
            output_dir = Path(self.out_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            weights = {}
            for index, layer in enumerate(layers):
                for name in ("w", "b", "gamma", "beta", "running_mean", "running_var"):
                    value = getattr(layer, name, None)
                    if isinstance(value, np.ndarray):
                        weights[f"layer_{index}_{name}"] = value
            np.savez_compressed(output_dir / "model_weights.npz", **weights)
        self.history = history
