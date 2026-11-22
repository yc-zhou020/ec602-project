"""ResNet-50 built with the NumPy layers in CNNTutorial."""

import argparse
import csv
import multiprocessing
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import CNNTutorial as cnnt
import numpy as np
from PIL import Image


class _StemPool(cnnt.Layer):
    """Use the tutorial max pool with one padded pixel on each edge."""

    def __init__(self):
        self.pool = cnnt.MaxPool(3, stride=2)

    def forward(self, x):
        padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
        return self.pool(padded)

    def backward(self, grad):
        return self.pool.backward(grad)[:, :, 1:-1, 1:-1]


def _filter_bank(rng, out_channels, in_channels, *, kernel_size):
    """Build a filter bank from CNNTutorial's square random kernels."""
    weights = np.empty((out_channels, in_channels, kernel_size, kernel_size))
    if kernel_size == 1:
        # Every normalized 1x1 RandKernel is [[1.0]].
        weights[...] = cnnt.RandKernel(1, seed=rng)
    else:
        for kernel in weights.reshape(-1, kernel_size, kernel_size):
            kernel[...] = cnnt.RandKernel(kernel_size, seed=rng)
    return cnnt.FilterBank(out_channels, filters=list(weights))


class Bottleneck(cnnt.Layer):
    """Add the residual and shortcut branches, then apply the activation."""

    def __init__(self, residual, activation, *, shortcut=None):
        self.residual = residual
        self.shortcut = shortcut
        self.activation = activation

    def forward(self, x):
        shortcut = x if self.shortcut is None else self.shortcut(x)
        return self.activation(self.residual(x) + shortcut)

    def backward(self, grad):
        grad = self.activation.backward(grad)
        shortcut_grad = grad if self.shortcut is None else self.shortcut.backward(grad)
        return self.residual.backward(grad) + shortcut_grad

    def step(self, learning_rate, weight_decay=0.0):
        self.residual.step(learning_rate, weight_decay)
        if self.shortcut is not None:
            self.shortcut.step(learning_rate, weight_decay)


class ResNet50(cnnt.Network):
    """Classify square NCHW RGB images and return class probabilities.

    Batch normalization uses batch statistics by default for training.
    Call eval() before inference and train() to resume training.
    """

    def __init__(self, num_classes=1000, *, seed=None):
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")

        rng = np.random.default_rng(seed)
        stem = cnnt.Network(
            cnnt.Conv(
                3, 64, filter_bank=_filter_bank(rng, 64, 3, kernel_size=7),
                padding=3, stride=2,
            ),
            cnnt.BatchNorm2D(64),
            cnnt.ReLu(),
            _StemPool(),
        )

        conv2_x = cnnt.Network(
            # conv2_1
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        64, 64, filter_bank=_filter_bank(rng, 64, 64, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(64),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        64, 64, filter_bank=_filter_bank(rng, 64, 64, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(64),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        64, 256, filter_bank=_filter_bank(rng, 256, 64, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                ),
                activation=cnnt.ReLu(),
                shortcut=cnnt.Network(
                    cnnt.Conv(
                        64, 256, filter_bank=_filter_bank(rng, 256, 64, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                ),
            ),
            # conv2_2
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        256, 64, filter_bank=_filter_bank(rng, 64, 256, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(64),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        64, 64, filter_bank=_filter_bank(rng, 64, 64, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(64),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        64, 256, filter_bank=_filter_bank(rng, 256, 64, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                ),
                activation=cnnt.ReLu(),
            ),
            # conv2_3
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        256, 64, filter_bank=_filter_bank(rng, 64, 256, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(64),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        64, 64, filter_bank=_filter_bank(rng, 64, 64, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(64),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        64, 256, filter_bank=_filter_bank(rng, 256, 64, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                ),
                activation=cnnt.ReLu(),
            ),
        )

        conv3_x = cnnt.Network(
            # conv3_1
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        256, 128, filter_bank=_filter_bank(rng, 128, 256, kernel_size=1),
                        padding=0, stride=2,
                    ),
                    cnnt.BatchNorm2D(128),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        128, 128, filter_bank=_filter_bank(rng, 128, 128, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(128),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        128, 512, filter_bank=_filter_bank(rng, 512, 128, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(512),
                ),
                activation=cnnt.ReLu(),
                shortcut=cnnt.Network(
                    cnnt.Conv(
                        256, 512, filter_bank=_filter_bank(rng, 512, 256, kernel_size=1),
                        padding=0, stride=2,
                    ),
                    cnnt.BatchNorm2D(512),
                ),
            ),
            # conv3_2
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        512, 128, filter_bank=_filter_bank(rng, 128, 512, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(128),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        128, 128, filter_bank=_filter_bank(rng, 128, 128, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(128),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        128, 512, filter_bank=_filter_bank(rng, 512, 128, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(512),
                ),
                activation=cnnt.ReLu(),
            ),
            # conv3_3
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        512, 128, filter_bank=_filter_bank(rng, 128, 512, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(128),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        128, 128, filter_bank=_filter_bank(rng, 128, 128, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(128),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        128, 512, filter_bank=_filter_bank(rng, 512, 128, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(512),
                ),
                activation=cnnt.ReLu(),
            ),
            # conv3_4
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        512, 128, filter_bank=_filter_bank(rng, 128, 512, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(128),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        128, 128, filter_bank=_filter_bank(rng, 128, 128, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(128),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        128, 512, filter_bank=_filter_bank(rng, 512, 128, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(512),
                ),
                activation=cnnt.ReLu(),
            ),
        )

        conv4_x = cnnt.Network(
            # conv4_1
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        512, 256, filter_bank=_filter_bank(rng, 256, 512, kernel_size=1),
                        padding=0, stride=2,
                    ),
                    cnnt.BatchNorm2D(256),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        256, 256, filter_bank=_filter_bank(rng, 256, 256, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        256, 1024, filter_bank=_filter_bank(rng, 1024, 256, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(1024),
                ),
                activation=cnnt.ReLu(),
                shortcut=cnnt.Network(
                    cnnt.Conv(
                        512, 1024, filter_bank=_filter_bank(rng, 1024, 512, kernel_size=1),
                        padding=0, stride=2,
                    ),
                    cnnt.BatchNorm2D(1024),
                ),
            ),
            # conv4_2
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        1024, 256, filter_bank=_filter_bank(rng, 256, 1024, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        256, 256, filter_bank=_filter_bank(rng, 256, 256, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        256, 1024, filter_bank=_filter_bank(rng, 1024, 256, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(1024),
                ),
                activation=cnnt.ReLu(),
            ),
            # conv4_3
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        1024, 256, filter_bank=_filter_bank(rng, 256, 1024, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        256, 256, filter_bank=_filter_bank(rng, 256, 256, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        256, 1024, filter_bank=_filter_bank(rng, 1024, 256, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(1024),
                ),
                activation=cnnt.ReLu(),
            ),
            # conv4_4
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        1024, 256, filter_bank=_filter_bank(rng, 256, 1024, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        256, 256, filter_bank=_filter_bank(rng, 256, 256, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        256, 1024, filter_bank=_filter_bank(rng, 1024, 256, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(1024),
                ),
                activation=cnnt.ReLu(),
            ),
            # conv4_5
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        1024, 256, filter_bank=_filter_bank(rng, 256, 1024, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        256, 256, filter_bank=_filter_bank(rng, 256, 256, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        256, 1024, filter_bank=_filter_bank(rng, 1024, 256, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(1024),
                ),
                activation=cnnt.ReLu(),
            ),
            # conv4_6
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        1024, 256, filter_bank=_filter_bank(rng, 256, 1024, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        256, 256, filter_bank=_filter_bank(rng, 256, 256, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(256),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        256, 1024, filter_bank=_filter_bank(rng, 1024, 256, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(1024),
                ),
                activation=cnnt.ReLu(),
            ),
        )

        conv5_x = cnnt.Network(
            # conv5_1
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        1024, 512, filter_bank=_filter_bank(rng, 512, 1024, kernel_size=1),
                        padding=0, stride=2,
                    ),
                    cnnt.BatchNorm2D(512),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        512, 512, filter_bank=_filter_bank(rng, 512, 512, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(512),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        512, 2048, filter_bank=_filter_bank(rng, 2048, 512, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(2048),
                ),
                activation=cnnt.ReLu(),
                shortcut=cnnt.Network(
                    cnnt.Conv(
                        1024, 2048, filter_bank=_filter_bank(rng, 2048, 1024, kernel_size=1),
                        padding=0, stride=2,
                    ),
                    cnnt.BatchNorm2D(2048),
                ),
            ),
            # conv5_2
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        2048, 512, filter_bank=_filter_bank(rng, 512, 2048, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(512),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        512, 512, filter_bank=_filter_bank(rng, 512, 512, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(512),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        512, 2048, filter_bank=_filter_bank(rng, 2048, 512, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(2048),
                ),
                activation=cnnt.ReLu(),
            ),
            # conv5_3
            Bottleneck(
                residual=cnnt.Network(
                    cnnt.Conv(
                        2048, 512, filter_bank=_filter_bank(rng, 512, 2048, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(512),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        512, 512, filter_bank=_filter_bank(rng, 512, 512, kernel_size=3),
                        padding=1, stride=1,
                    ),
                    cnnt.BatchNorm2D(512),
                    cnnt.ReLu(),
                    cnnt.Conv(
                        512, 2048, filter_bank=_filter_bank(rng, 2048, 512, kernel_size=1),
                        padding=0, stride=1,
                    ),
                    cnnt.BatchNorm2D(2048),
                ),
                activation=cnnt.ReLu(),
            ),
        )

        super().__init__(
            stem,
            conv2_x,
            conv3_x,
            conv4_x,
            conv5_x,
            cnnt.GlobalAveragePool(),
            cnnt.FC(2048, num_classes, seed=rng),
            cnnt.SoftMax(),
        )

    def train(self, mode=True):
        """Select whether batch normalization uses batch or running statistics."""
        for layer in _model_layers(self):
            if isinstance(layer, cnnt.BatchNorm2D):
                layer.training = mode
        return self

    def eval(self):
        """Use running batch-normalization statistics."""
        return self.train(False)


def _load_cub(root):
    """Read CUB image paths and zero-based class labels."""
    if not (root / "images.txt").is_file():
        root = root / "CUB_200_2011"
    if not (root / "images.txt").is_file():
        raise FileNotFoundError(f"CUB metadata not found at {root / 'images.txt'}")

    entries = [line.split(maxsplit=1) for line in (root / "images.txt").read_text().splitlines()]
    class_ids = dict(line.split() for line in (root / "image_class_labels.txt").read_text().splitlines())
    labels = np.array([int(class_ids[image_id]) - 1 for image_id, _ in entries])
    paths = [root / "images" / relative_path for _, relative_path in entries]
    return paths, labels


def _load_batch(paths, indices, canvas_size):
    """Center-pad original RGB pixels to a common square for NCHW batching."""
    batch = np.zeros((len(indices), 3, canvas_size, canvas_size))
    for row, index in enumerate(indices):
        with Image.open(paths[index]) as image:
            width, height = image.size
            if max(width, height) > canvas_size:
                raise ValueError(f"Image {paths[index]} exceeds the {canvas_size}px input canvas")
            top = (canvas_size - height) // 2
            left = (canvas_size - width) // 2
            pixels = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
            batch[row, :, top:top + height, left:left + width] = pixels / 255.0
    return batch


def _split_cub(labels, rng, images_per_class=None):
    """Cap each species' sample count, then allocate about 20% to validation."""
    _, groups, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if images_per_class is not None:
        counts = np.minimum(counts, images_per_class)
    validation_counts = counts // 5
    remaining = (counts.sum() + 2) // 5 - validation_counts.sum()
    priority = np.argsort(-(counts % 5), kind="stable")
    validation_counts[priority[:remaining]] += 1

    training, validation = [], []
    for group, validation_count in enumerate(validation_counts):
        indices = rng.permutation(np.flatnonzero(groups == group))[:counts[group]]
        validation.extend(indices[:validation_count])
        training.extend(indices[validation_count:])
    return np.array(training, dtype=np.intp), np.array(validation, dtype=np.intp)


def _model_layers(network):
    for layer in network.expand_layers():
        if isinstance(layer, Bottleneck):
            yield from _model_layers(layer.residual)
            if layer.shortcut is not None:
                yield from _model_layers(layer.shortcut)
        else:
            yield layer


def _inference_arrays(model):
    """Yield the parameters and running statistics needed for validation."""
    for layer in _model_layers(model):
        if isinstance(layer, (cnnt.Conv, cnnt.FC)):
            yield layer.w
            yield layer.b
        elif isinstance(layer, cnnt.BatchNorm2D):
            yield layer.scale
            yield layer.bias
            yield layer.running_mean
            yield layer.running_var


def _write_validation_state(backbone, path):
    # Workers map the same file and refresh their local models once per epoch.
    with path.open("wb") as handle:
        for array in _inference_arrays(backbone):
            array.tofile(handle)


class _BatchWorker:
    def __init__(self, paths, labels, canvas_size, factor, snapshot):
        self.paths = paths
        self.labels = labels
        self.canvas_size = canvas_size
        self.factor = factor
        self.snapshot = snapshot
        self.model = None
        self.epoch = None

    def load(self, indices):
        return _load_batch(self.paths, indices, self.canvas_size)

    def validate(self, indices, epoch):
        if self.model is None:
            backbone = ResNet50(num_classes=200, seed=0).eval()
            self.model = cnnt.Network(
                cnnt.DownSample(s=self.factor, K=3 if self.factor > 1 else 1),
                backbone,
            )
        if self.epoch != epoch:
            state = np.memmap(self.snapshot, dtype=np.float64, mode="r")
            offset = 0
            for array in _inference_arrays(self.model[1]):
                end = offset + array.size
                array[...] = state[offset:end].reshape(array.shape)
                offset = end
            del state
            self.epoch = epoch
        probabilities = self.model(self.load(indices))
        return np.count_nonzero(probabilities.argmax(axis=1) == self.labels[indices])


def _init_batch_worker(*args):
    global _batch_worker
    _batch_worker = _BatchWorker(*args)


def _load_batch_task(indices):
    return _batch_worker.load(indices)


def _validate_batch_task(indices, epoch):
    return _batch_worker.validate(indices, epoch)


def _batch_indices(indices, batch_size):
    for start in range(0, len(indices), batch_size):
        yield indices[start:start + batch_size]


def _ordered_batches(pool, task, batches, limit, *args):
    """Keep at most limit tasks pending and yield results in input order."""
    batches = iter(batches)
    pending = deque(
        (indices, pool.submit(task, indices, *args))
        for indices in islice(batches, limit)
    )
    while pending:
        indices, future = pending.popleft()
        result = future.result()
        next_indices = next(batches, None)
        if next_indices is not None:
            pending.append((next_indices, pool.submit(task, next_indices, *args)))
        yield indices, result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train ResNet-50 on CUB-200-2011.")
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent / "CUB_200_2011")
    parser.add_argument(
        "--images-per-class",
        type=int,
        help="Maximum total images per class across training and validation (default: all)",
    )
    parser.add_argument("--image-size", type=int, default=32, help="Square size after DownSample (default: 32)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1, help="Batch loader and validation processes (default: 1, serial)")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metrics", type=Path, default=Path("resnet50_metrics.csv"))
    args = parser.parse_args(argv)
    if args.image_size < 1 or args.batch_size < 1 or args.seed < 0:
        parser.error("image size and batch size must be positive and seed must be non-negative")
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.images_per_class is not None and args.images_per_class < 1:
        parser.error("images per class must be positive")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be finite and positive")

    paths, labels = _load_cub(args.dataset)
    rng = np.random.default_rng(args.seed)
    training, validation = _split_cub(labels, rng, args.images_per_class)
    if not training.size or not validation.size:
        parser.error("the dataset must yield non-empty training and validation splits")
    print(f"Training images: {len(training)} | Validation images: {len(validation)}", flush=True)

    # CUB images are at most 500 pixels on either side. Round the padded
    # canvas up to a multiple of the requested size for integer downsampling.
    factor = (500 + args.image_size - 1) // args.image_size
    canvas_size = factor * args.image_size
    backbone = ResNet50(num_classes=200, seed=args.seed)
    model = cnnt.Network(
        cnnt.DownSample(s=factor, K=3 if factor > 1 else 1),
        backbone,
    )
    loss_function = cnnt.CrossEntropyLoss()
    num_epochs = 5
    snapshot_directory = TemporaryDirectory() if args.workers > 1 else nullcontext()
    with snapshot_directory as directory, args.metrics.open("w", newline="") as metrics_file:
        snapshot = Path(directory) / "validation-state.bin" if directory is not None else None
        pool_context = nullcontext() if snapshot is None else ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_batch_worker,
            initargs=(paths, labels, canvas_size, factor, snapshot),
        )
        metrics = csv.writer(metrics_file)
        metrics.writerow(("epoch", "training_loss", "test_accuracy"))
        metrics_file.flush()
        with pool_context as pool:
            for epoch in range(1, num_epochs + 1):
                backbone.train()
                batches = _batch_indices(rng.permutation(training), args.batch_size)
                if pool is None:
                    loaded_batches = ((batch, _load_batch(paths, batch, canvas_size)) for batch in batches)
                else:
                    loaded_batches = _ordered_batches(pool, _load_batch_task, batches, args.workers)
                total_loss = 0.0
                for batch, images in loaded_batches:
                    probabilities = model(images)
                    total_loss += loss_function(probabilities, labels[batch]) * len(batch)
                    # DownSample has fixed kernels and the input pixels need no gradient.
                    backbone.backward(loss_function.backward())
                    model.step(args.learning_rate)

                backbone.eval()
                batches = _batch_indices(validation, args.batch_size)
                if pool is None:
                    correct = 0
                    for batch in batches:
                        probabilities = model(_load_batch(paths, batch, canvas_size))
                        correct += np.count_nonzero(probabilities.argmax(axis=1) == labels[batch])
                else:
                    _write_validation_state(backbone, snapshot)
                    correct = sum(
                        count for _, count in _ordered_batches(
                            pool, _validate_batch_task, batches, args.workers, epoch
                        )
                    )

                training_loss = total_loss / len(training)
                test_accuracy = correct / len(validation)
                metrics.writerow((epoch, training_loss, test_accuracy))
                metrics_file.flush()
                print(
                    f"Epoch {epoch}/{num_epochs} | Training loss: {training_loss:.4f}"
                    f" | Test accuracy (validation): {test_accuracy:.2%}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
