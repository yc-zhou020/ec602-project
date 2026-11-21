"""Shared fixtures for CNNTutorial tests.

Run with: uv run pytest tests/test_CNNTutorial.py
The lines_dataset fixture recreates data/raw/Horiz_Verti_Lines in a temporary
folder: 200 32x32 RGB images, using SEED, noise mean 0 and variance 0.01,
with 80 training and 20 test images per class.
"""

import pytest
from pathlib import Path

from matplotlib.image import imread, imsave
import numpy as np

import CNNTutorial as cnnt


SEED = 50

MIN_LINE_WIDTH = 2
MAX_LINE_WIDTH = 3
MIN_ASPECT_RATIO = 7


def generate_lines_dataset(output, seed=SEED):
    """Generate the image dataset at output and return its directory.

    Layout matches data/raw/Horiz_Verti_Lines: images/, classes.txt,
    images.txt, image_class_labels.txt and train_test_split.txt.
    Metadata uses class IDs 1=vertical and 2=horizontal; subtract one when
    supplying these labels to CNNTutorial classification functions.
    Images have width 2 or 3, length / width > 7, and random RGB line colors.
    """
    output = Path(output)
    rng = np.random.default_rng(seed)
    size = 32
    mean = 0.0
    variance = 0.01
    images_per_class = 100
    training_per_class = 80
    max_width = min(MAX_LINE_WIDTH, (size - 1) // MIN_ASPECT_RATIO)
    if max_width < MIN_LINE_WIDTH:
        raise ValueError("size must be at least 15 to fit a line with aspect ratio > 7")
    image_rows = []
    label_rows = []
    split_rows = []
    class_rows = []
    image_id = 1

    for class_id, class_name in [(1, "vertical"), (2, "horizontal")]:
        folder = f"{class_id:03d}.{class_name}"
        (output / "images" / folder).mkdir(parents=True, exist_ok=True)
        class_rows.append(f"{class_id} {class_name}\n")
        training_indices = rng.permutation(images_per_class)[:training_per_class]
        for index in range(images_per_class):
            pixels = np.zeros((size, size, 3))
            width = int(rng.integers(MIN_LINE_WIDTH, max_width + 1))
            minimum_length = MIN_ASPECT_RATIO * width + 1
            length = int(rng.integers(minimum_length, size + 1))
            start = int(rng.integers(0, size - length + 1))
            position = int(rng.integers(0, size - width + 1))
            color = rng.integers(1, 256, size=3) / 255.0
            if class_name == "vertical":
                pixels[start:start + length, position:position + width, :] = color
            else:
                pixels[position:position + width, start:start + length, :] = color
            # Noise is added before clipping and quantization to uint8.
            pixels += rng.normal(mean, np.sqrt(variance), pixels.shape)
            pixels = np.round(np.clip(pixels, 0.0, 1.0) * 255).astype(np.uint8)
            relative_path = f"{folder}/{class_name}_{index + 1:03d}.png"
            imsave(output / "images" / relative_path, pixels, format="png")
            image_rows.append(f"{image_id} {relative_path}\n")
            label_rows.append(f"{image_id} {class_id}\n")
            is_training = int(index in training_indices)
            split_rows.append(f"{image_id} {is_training}\n")
            image_id += 1

    (output / "images.txt").write_text("".join(image_rows), encoding="utf-8")
    (output / "image_class_labels.txt").write_text("".join(label_rows), encoding="utf-8")
    (output / "train_test_split.txt").write_text("".join(split_rows), encoding="utf-8")
    (output / "classes.txt").write_text("".join(class_rows), encoding="utf-8")
    return output


def load_dataset(
    dataset_dir, image_size = (16, 16),
    train_per_class = None,
    shuffle = True, seed = SEED,):
    """Load images and metadata from dataset_dir (data/data_format.md layout).

    Inputs: image_size is reserved (no resizing is currently performed).
    train_per_class overrides the split; shuffle/seed set the training order.
    Returns: x_train, y_train, x_test, y_test, class_names.
    Images: float (B, C, H, W), preserving original size; all images must share shape.
    Labels: integer (B,), indexing class_names from 0.
    PNG pixels are in [0, 1]; other formats follow imread's range.
    """
    root = Path(dataset_dir)
    if not root.is_absolute():
        for base in (Path.cwd(), *Path.cwd().parents):
            candidate = base / root
            if candidate.is_dir():
                root = candidate
                break
    if train_per_class is not None and train_per_class < 1:
        raise ValueError("train_per_class must be positive")

    paths = {}
    labels = {}
    splits = {}
    classes = {}
    for filename, rows in [
        ("images.txt", paths),
        ("image_class_labels.txt", labels),
        ("train_test_split.txt", splits),
        ("classes.txt", classes),
    ]:
        with open(root / filename, encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                key, value = line.strip().split(maxsplit=1)
                key = int(key)
                if key in rows:
                    raise ValueError(f"duplicate ID {key} in {filename}")
                rows[key] = value

    if not paths:
        raise ValueError("images.txt must contain at least one image")
    if paths.keys() != labels.keys():
        raise ValueError("image IDs in images.txt and image_class_labels.txt must match")
    if paths.keys() != splits.keys():
        raise ValueError("image IDs in images.txt and train_test_split.txt must match")

    class_names = []
    class_indices = {}
    for class_id in sorted(classes):
        class_indices[class_id] = len(class_names)
        class_names.append(classes[class_id])

    train_images, train_labels = [], []
    test_images, test_labels = [], []
    class_counts = {}
    original_shape = None
    for image_id in sorted(paths):
        class_id = int(labels[image_id])
        if class_id not in class_indices:
            raise ValueError(f"unknown class ID for image {image_id}")
        split = splits[image_id]
        if split not in ("0", "1"):
            raise ValueError(f"invalid train/test flag for image {image_id}")
        if train_per_class is not None:
            count = class_counts.get(class_id, 0)
            split = "1" if count < train_per_class else "0"
            class_counts[class_id] = count + 1
        image_path = root / "images" / paths[image_id]
        try:
            original = imread(image_path)
        except ValueError as error:
            raise ValueError(f"Cannot read image {image_path}: {error}")
        if original.ndim == 2:
            original = original.reshape(original.shape[0], original.shape[1], 1)
        if original_shape is None:
            original_shape = original.shape
            height, width, channels = original_shape
        if original.shape != original_shape:
            raise ValueError("All dataset images must have the same original shape")
        # Reserved resizing stage: original (H, W, C) -> processed (H, W, C).
        processed = original
        pixels = processed.transpose(2, 0, 1)
        label = class_indices[class_id]
        if split == "1":
            train_images.append(pixels)
            train_labels.append(label)
        else:
            test_images.append(pixels)
            test_labels.append(label)

    # reshape preserves the expected four axes even for an empty split.
    x_train = np.array(train_images, dtype=float).reshape(-1, channels, height, width)
    x_test = np.array(test_images, dtype=float).reshape(-1, channels, height, width)
    y_train = np.array(train_labels, dtype=int)
    y_test = np.array(test_labels, dtype=int)
    if shuffle:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(y_train))
        x_train = x_train[indices]
        y_train = y_train[indices]
    return x_train, y_train, x_test, y_test, class_names


@pytest.fixture
def lines_dataset(tmp_path):
    """Return a generated dataset directory isolated for each test."""
    return generate_lines_dataset(tmp_path / "Horiz_Verti_Lines")


'''
Test Cases:
'''

def test_different_kernel_size():
    kernel1 = cnnt.Binomial(K=3)
    kernel2 = cnnt.Box(K=5)

    with pytest.raises(ValueError, match="kernel shapes") as error:
        cnnt.Filter(C_in=3, kernels=[kernel1, kernel2, kernel1])

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'kernel shapes': expected identical square two-dimensional shapes, got ((3, 3), (5, 5), (3, 3))."


def test_one_dimensional_kernel():
    with pytest.raises(ValueError, match="kernel dimensions") as error:
        cnnt.Kernel(np.array([1, 2, 3]), gain=1, K=3)

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'kernel dimensions': expected 2, got 1."


def test_three_dimensional_kernel():
    with pytest.raises(ValueError, match="kernel dimensions") as error:
        cnnt.Kernel(np.ones((1, 3, 3)), gain=1, K=3)

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'kernel dimensions': expected 2, got 3."


def test_non_square_kernel():
    with pytest.raises(ValueError, match="kernel shape") as error:
        cnnt.Kernel(np.ones((3, 5)), gain=1, K=3)

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'kernel shape': expected equal height and width, got (3, 5)."


def test_empty_kernel():
    with pytest.raises(ValueError, match="kernel shape") as error:
        cnnt.Kernel(np.empty((0, 0)), gain=1, K=0)

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'kernel shape': expected non-empty dimensions, got (0, 0)."


def test_kernel_size_disagree_K():
    with pytest.raises(ValueError) as error:
        cnnt.Kernel(cnnt.Binomial(K=3), gain=1, K=5)

    assert error.type == ValueError


def test_filter_C_in_mismatch_number_of_kernels():
    with pytest.raises(ValueError, match="C_in") as error:
        cnnt.Filter(C_in=3, kernels=[cnnt.Box(K=3), cnnt.Gabor(K=3)])

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'C_in': expected 2, got 3."


def test_filter_empty_kernel_list():
    with pytest.raises(ValueError, match="kernels count") as error:
        cnnt.Filter(C_in=1, kernels=[])

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'kernels count': expected at least 1, got 0."


def test_filter_bank_C_out_mismatch_number_of_filter():
    with pytest.raises(ValueError, match="C_out") as error:
        cnnt.FilterBank(C_out=3, filters=[np.stack([cnnt.Binomial(K=3) for _ in range(3)]), np.stack([cnnt.Box(K=3) for _ in range(3)])])

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'C_out': expected 2, got 3."


def test_filter_bank_different_input_channels():
    with pytest.raises(ValueError, match="filter shapes") as error:
        cnnt.FilterBank(C_out=2, filters=[np.stack([cnnt.RandKernel(K=3) for _ in range(3)]), np.asarray(cnnt.Binomial(K=3))[None, :, :]])

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'filter shapes': expected identical non-empty (C_in, K, K) shapes, got ((3, 3, 3), (1, 3, 3))."


def test_filter_bank_different_kernel_size():
    with pytest.raises(ValueError, match="filter shapes") as error:
        cnnt.FilterBank(C_out=2, filters=[np.stack([cnnt.Box(K=3) for _ in range(3)]), np.stack([cnnt.Gabor(K=5) for _ in range(3)])])

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'filter shapes': expected identical non-empty (C_in, K, K) shapes, got ((3, 3, 3), (3, 5, 5))."


def test_filter_bank_empty_input_channels():
    with pytest.raises(ValueError, match="filter shapes") as error:
        cnnt.FilterBank(C_out=1, filters=[np.asarray(cnnt.SobelFeldman(K=3))[None, :, :][:0]])

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'filter shapes': expected identical non-empty (C_in, K, K) shapes, got ((0, 3, 3),)."


def test_filter_bank_empty_filter_list():
    with pytest.raises(ValueError, match="filters count") as error:
        cnnt.FilterBank(C_out=1, filters=[])

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'filters count': expected at least 1, got 0."


def test_filter_empty_kernel():
    filter1 = cnnt.Filter(C_in=1, kernels=[np.asarray(cnnt.RandKernel(K=3))[:0, :0]])

    assert filter1.shape == (1, 0, 0)


def test_square_kernel():
    values = cnnt.Binomial(K=3)
    kernel = cnnt.Kernel(values, gain=1, K=3)

    assert kernel.shape == (3, 3)
    assert np.array_equal(kernel, values)

def test_model_accuracy(lines_dataset):

    x_train, y_train, x_test, y_test, _ = load_dataset(lines_dataset)
    x_train = x_train[:, :3]
    x_test = x_test[:, :3]


    vertical = cnnt.SobelFeldman(3, direction="y")
    horizontal = cnnt.SobelFeldman(3, direction="x")
    thirdkernel = cnnt.Laplacian(3)

    filter1 = cnnt.Filter(C_in=3,kernels=[vertical,vertical,vertical])
    filter2 = cnnt.Filter(C_in=3,kernels=[horizontal,horizontal,horizontal])
    filter3 = cnnt.Filter(C_in=3,kernels=[thirdkernel,thirdkernel,thirdkernel])
    filterbank1 = cnnt.FilterBank(C_out=3,filters=[filter1,filter2,filter3])

    layer1 = cnnt.Network(
        cnnt.Conv(C_out=3,C_in=3,filter_bank=filterbank1),
        cnnt.MeanPool()
    )
    layer2 = cnnt.Network(
        cnnt.Conv(C_out=3,C_in=3,filter_bank=filterbank1),
        cnnt.MaxPool()
    )


    model = cnnt.Network(
        layer1,
        layer2,
        cnnt.GlobalAveragePool(),
        cnnt.FC(C_in=3, C_out=3, seed=SEED),
        cnnt.FC(C_in=3, C_out=2, seed=SEED),
        cnnt.SoftMax()
    )


    history = cnnt.Train(
        model=model, images=x_train, labels=y_train,
        num_epochs=5, learning_rate=0.001, batch_size=5, shuffle=True, seed=SEED,
        test_images=x_test, test_labels=y_test,
    )
    probabilities = model(x_test)
    predictions = np.argmax(probabilities, axis=1)
    accuracy = np.mean(predictions == y_test)

    assert 0.65 <= accuracy


def test_global_average_pool_five_dimensional_gradient():
    layer = cnnt.GlobalAveragePool()
    images = np.ones((1, 1, 2, 3, 4))
    output = layer(images)
    gradient = layer.backward(np.ones_like(output))

    assert gradient.shape == images.shape
    assert np.allclose(gradient, np.full(images.shape, 1 / 6))


def test_network_shared_layer_gradient():
    layer = cnnt.FC(C_in=2, C_out=2, seed=SEED)
    layer.w = np.eye(2)
    layer.b = np.zeros(2)
    model = cnnt.Network(layer, layer)
    images = np.array([[1.0, 2.0]])
    output = model(images)
    model.backward(np.ones_like(output))

    assert np.array_equal(output, images)
    assert np.allclose(layer.dw, np.array([[2.0, 2.0], [4.0, 4.0]]))


def test_conv_C_out_smaller_than_number_of_filters():
    kernel = cnnt.Binomial(K=3)
    filter1 = cnnt.Filter(C_in=3, kernels=[kernel, kernel, kernel])
    filter_bank = cnnt.FilterBank(C_out=3, filters=[filter1, filter1, filter1])

    with pytest.raises(ValueError, match="filter_bank shape") as error:
        cnnt.Conv(C_in=3, C_out=2, filter_bank=filter_bank)

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'filter_bank shape': expected (2, 3, 3, 3), got (3, 3, 3, 3)."


def test_conv_C_out_larger_than_number_of_filters():
    kernel = cnnt.Box(K=3)
    filter1 = cnnt.Filter(C_in=3, kernels=[kernel, kernel, kernel])
    filter_bank = cnnt.FilterBank(C_out=2, filters=[filter1, filter1])

    with pytest.raises(ValueError, match="filter_bank shape") as error:
        cnnt.Conv(C_in=3, C_out=3, filter_bank=filter_bank)

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'filter_bank shape': expected (3, 3, 3, 3), got (2, 3, 3, 3)."


def test_conv_C_out_matches_number_of_filters():
    kernel = cnnt.Gabor(K=3)
    filter1 = cnnt.Filter(C_in=3, kernels=[kernel, kernel, kernel])
    filter_bank = cnnt.FilterBank(C_out=2, filters=[filter1, filter1])
    layer = cnnt.Conv(C_in=3, C_out=2, filter_bank=filter_bank)
    output = layer(np.ones((2, 3, 5, 5)))

    assert output.shape == (2, 2, 5, 5)


def test_fc_C_in_mismatch_previous_output_features():
    kernel = cnnt.Binomial(K=3)
    filter1 = cnnt.Filter(C_in=1, kernels=[kernel])
    filter_bank = cnnt.FilterBank(C_out=3, filters=[filter1, filter1, filter1])
    model = cnnt.Network(
        cnnt.Conv(C_in=1, C_out=3, filter_bank=filter_bank),
        cnnt.GlobalAveragePool(),
        cnnt.FC(C_in=2, C_out=2, seed=SEED),
    )

    with pytest.raises(ValueError) as error:
        model(np.ones((2, 1, 5, 5)))

    assert error.type == ValueError
    assert str(error.value) == "FC: expected 2 input features, got 3 (input shape: (2, 3)). Set C_in=3 or adjust the preceding layer's output features."


def test_fc_C_in_matches_previous_output_features():
    kernel = cnnt.Binomial(K=3)
    filter1 = cnnt.Filter(C_in=1, kernels=[kernel])
    filter_bank = cnnt.FilterBank(C_out=3, filters=[filter1, filter1, filter1])
    model = cnnt.Network(
        cnnt.Conv(C_in=1, C_out=3, filter_bank=filter_bank),
        cnnt.GlobalAveragePool(),
        cnnt.FC(C_in=3, C_out=2, seed=SEED),
    )
    output = model(np.ones((2, 1, 5, 5)))

    assert output.shape == (2, 2)


def test_conv_C_in_mismatch_filter_bank_channels():
    kernel = cnnt.SobelFeldman(K=3)
    filter1 = cnnt.Filter(C_in=3, kernels=[kernel, kernel, kernel])
    filter_bank = cnnt.FilterBank(C_out=2, filters=[filter1, filter1])

    with pytest.raises(ValueError, match="filter_bank shape") as error:
        cnnt.Conv(C_in=1, C_out=2, filter_bank=filter_bank)

    assert error.type == ValueError
    assert str(error.value) == "Invalid value for 'filter_bank shape': expected (2, 1, 3, 3), got (2, 3, 3, 3)."


def test_conv_C_in_matches_filter_bank_channels():
    kernel = cnnt.SobelFeldman(K=3)
    filter1 = cnnt.Filter(C_in=1, kernels=[kernel])
    filter_bank = cnnt.FilterBank(C_out=2, filters=[filter1, filter1])
    model = cnnt.Network(
        cnnt.Conv(C_in=1, C_out=2, filter_bank=filter_bank),
        cnnt.MaxPool(K=2),
    )
    output = model(np.ones((2, 1, 6, 6)))

    assert output.shape == (2, 2, 3, 3)


def test_network_expand_layers_execution_order():
    layer1 = cnnt.ReLu()
    layer2 = cnnt.MeanPool()
    layer3 = cnnt.GlobalAveragePool()
    layer4 = cnnt.FC(C_in=3, C_out=2, seed=SEED)
    layer5 = cnnt.SoftMax()
    model = cnnt.Network(
        cnnt.Network(layer1, cnnt.Network(layer2, layer3)),
        layer4,
        cnnt.Network(layer5),
    )
    layers = list(model.expand_layers())

    assert len(layers) == 5
    assert layers[0] is layer1
    assert layers[1] is layer2
    assert layers[2] is layer3
    assert layers[3] is layer4
    assert layers[4] is layer5
    assert all(not isinstance(layer, cnnt.Network) for layer in layers)


def test_each_layer_numerical_gradient(lines_dataset):

    x_train, y_train, x_test, y_test, _ = load_dataset(lines_dataset)
    x_train = x_train[:, :3]
    x_test = x_test[:, :3]


    vertical = cnnt.SobelFeldman(3, direction="y")
    horizontal = cnnt.SobelFeldman(3, direction="x")
    thirdkernel = cnnt.Laplacian(3)

    filter1 = cnnt.Filter(C_in=3,kernels=[vertical,vertical,vertical])
    filter2 = cnnt.Filter(C_in=3,kernels=[horizontal,horizontal,horizontal])
    filter3 = cnnt.Filter(C_in=3,kernels=[thirdkernel,thirdkernel,thirdkernel])
    filterbank1 = cnnt.FilterBank(C_out=3,filters=[filter1,filter2,filter3])

    layer1 = cnnt.Network(
        cnnt.Conv(C_out=3,C_in=3,filter_bank=filterbank1),
        cnnt.MeanPool()
    )
    layer2 = cnnt.Network(
        cnnt.Conv(C_out=3,C_in=3,filter_bank=filterbank1),
        cnnt.MaxPool()
    )


    model = cnnt.Network(
        layer1,
        layer2,
        cnnt.GlobalAveragePool(),
        cnnt.FC(C_in=3, C_out=3, seed=SEED),
        cnnt.FC(C_in=3, C_out=2, seed=SEED),
        cnnt.SoftMax()
    )


    history = cnnt.Train(
        model=model, images=x_train, labels=y_train,
        num_epochs=5, learning_rate=0.001, batch_size=5, shuffle=True, seed=SEED,
        test_images=x_test, test_labels=y_test,
    )
    rng = np.random.default_rng(SEED)
    epsilon = 1e-5
    layer_input = x_test[:2].copy()

    for layer_index, layer in enumerate(model.expand_layers()):
        output = layer(layer_input)
        upstream_gradient = rng.normal(size=output.shape)
        input_gradient = layer.backward(upstream_gradient).copy()
        assert input_gradient.shape == layer_input.shape

        # Check d(sum(output * upstream_gradient)) / d(input).
        indices = rng.choice(layer_input.size, size=min(5, layer_input.size), replace=False)
        for flat_index in indices:
            index = np.unravel_index(flat_index, layer_input.shape)
            plus_input = layer_input.copy()
            minus_input = layer_input.copy()
            plus_input[index] += epsilon
            minus_input[index] -= epsilon
            plus_loss = np.sum(layer(plus_input) * upstream_gradient)
            minus_loss = np.sum(layer(minus_input) * upstream_gradient)
            numerical_gradient = (plus_loss - minus_loss) / (2 * epsilon)

            assert np.isclose(input_gradient[index], numerical_gradient, rtol=1e-4, atol=1e-6), (
                layer_index, type(layer).__name__, "input", index,
                input_gradient[index], numerical_gradient,
            )

        # Restore forward caches before checking parameter gradients.
        layer(layer_input)
        layer.backward(upstream_gradient)
        for parameter_name in ("w", "b"):
            if not hasattr(layer, parameter_name):
                continue
            parameter = getattr(layer, parameter_name)
            parameter_gradient = getattr(layer, "d" + parameter_name).copy()
            assert parameter_gradient.shape == parameter.shape
            indices = rng.choice(parameter.size, size=min(5, parameter.size), replace=False)
            for flat_index in indices:
                index = np.unravel_index(flat_index, parameter.shape)
                original = parameter[index]
                try:
                    parameter[index] = original + epsilon
                    plus_loss = np.sum(layer(layer_input) * upstream_gradient)
                    parameter[index] = original - epsilon
                    minus_loss = np.sum(layer(layer_input) * upstream_gradient)
                finally:
                    parameter[index] = original
                numerical_gradient = (plus_loss - minus_loss) / (2 * epsilon)

                assert np.isclose(parameter_gradient[index], numerical_gradient, rtol=1e-4, atol=1e-6), (
                    layer_index, type(layer).__name__, parameter_name, index,
                    parameter_gradient[index], numerical_gradient,
                )

        layer_input = output.copy()
