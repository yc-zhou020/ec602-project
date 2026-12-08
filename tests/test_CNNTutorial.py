"""Tests for the current CNNTutorial modules and COCO line dataset."""

import pytest
import numpy as np

import CNNTutorial as cnnt
from CNNTutorial.data_loader import COCODataLoader
from CNNTutorial.dataset_generator import LineDataset


SEED = 50

@pytest.fixture
def coco_lines_dataset(tmp_path):
    return LineDataset(tmp_path / "LineDataset", seed=SEED)


def build_line_model()->cnnt.Network:
    """Build the line CNN from the public CNNTutorial components."""
    kernel1 = cnnt.SobelFeldman(3, direction="x")
    kernel2 = cnnt.SobelFeldman(3, direction="y")
    kernel3 = cnnt.Binomial(3)
    filter1 = cnnt.Filter(C_in=3, kernels=[kernel1, kernel1, kernel1])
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

def test_cross_entropy_logits_value():
    logits = np.array([[2.0, -1.0, 0.5], [-3.0, 2.0, 0.0]])
    labels = np.array([1, 0])
    # Smaller logits have higher probability: p(class) = exp(-logit) / sum(exp(-logits)).
    # p(label 1 | row 1) = exp(1) / (exp(-2) + exp(1) + exp(-0.5)) = 0.7855970345892759
    # p(label 0 | row 2) = exp(3) / (exp(3) + exp(-2) + exp(0)) = 0.9464991225528935
    # Mean loss = -(log(0.7855970345892759) + log(0.9464991225528935)) / 2.
    expected_loss = 0.14814826601715228
    value = cnnt.CrossEntropyLoss()(logits, labels)
    assert np.isclose(value, expected_loss)


def test_mse_gradient():
    predictions = np.array([[1.0, 3.0], [-2.0, 4.0]])
    targets = np.array([[0.0, 1.0], [-1.0, 5.0]])
    loss = cnnt.MSE()

    assert np.isclose(loss(predictions, targets), 1.75)
    gradient = loss.backward()
    epsilon = 1e-6
    for index in np.ndindex(predictions.shape):
        plus = predictions.copy()
        minus = predictions.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        numerical_gradient = (
            cnnt.MSE()(plus, targets) - cnnt.MSE()(minus, targets)
        ) / (2 * epsilon)
        assert np.isclose(gradient[index], numerical_gradient, atol=1e-7)

    with pytest.raises(ValueError, match="targets shape"):
        cnnt.MSE()(np.ones((2, 1)), np.ones((2, 2)))


def test_model_accuracy(coco_lines_dataset):
    model = build_line_model()
    cnnt.TrainClassification(
        model=model,
        dataset_dir=coco_lines_dataset,
        dataloader=COCODataLoader,
        num_epochs=9,
        learning_rate=1.0,
        weight_decay=0.001,
        batch_size=64,
        seed=SEED,
    )

    model.eval()
    test_loader = COCODataLoader(
        coco_lines_dataset, split="test", batch_size=32, shuffle=False,
    )
    correct = 0
    total = 0
    for images, labels in test_loader:
        predictions = np.argmin(model(images), axis=1)
        correct += int(np.count_nonzero(predictions == labels))
        total += len(labels)
    accuracy = correct / total

    assert accuracy >= 0.70


def test_train_classification_accepts_custom_dataloader(tmp_path):
    created_splits = []

    class CustomDataLoader:
        def __init__(self, dataset_dir, split, **kwargs):
            assert dataset_dir == tmp_path
            created_splits.append(split)

        def __iter__(self):
            yield np.array([[0.0], [1.0]]), np.array([0, 1])

    model = cnnt.Network(cnnt.FC(C_in=1, C_out=2, seed=SEED))
    cnnt.TrainClassification(
        model=model, dataset_dir=tmp_path, dataloader=CustomDataLoader,
        num_epochs=1, batch_size=2, seed=SEED,
    )

    assert created_splits == ["train", "validation"]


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
    layer5 = cnnt.Tanh()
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


def test_each_layer_numerical_gradient(coco_lines_dataset):
    model = build_line_model()
    test_loader = COCODataLoader(
        coco_lines_dataset, split="test", batch_size=2, shuffle=False,
    )
    layer_input, _ = next(iter(test_loader))
    layer_input = layer_input.astype(float)
    rng = np.random.default_rng(SEED)
    epsilon = 1e-5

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


def test_coco_dataloader_split_none(coco_lines_dataset):
    with pytest.raises(TypeError) as error:
        COCODataLoader(coco_lines_dataset, split=None)  # ty: ignore[invalid-argument-type]
    assert error.type == TypeError


def test_coco_dataloader_split_val(coco_lines_dataset):
    with pytest.raises(ValueError) as error:
        COCODataLoader(coco_lines_dataset, split="val")
    assert error.type == ValueError


def test_coco_dataloader_validation_fraction_zero_int(coco_lines_dataset):
    with pytest.raises(TypeError) as error:
        COCODataLoader(coco_lines_dataset, validation_fraction=0)
    assert error.type == TypeError


def test_coco_dataloader_validation_fraction_one_int(coco_lines_dataset):
    with pytest.raises(TypeError) as error:
        COCODataLoader(coco_lines_dataset, validation_fraction=1)
    assert error.type == TypeError


def test_coco_dataloader_validation_fraction_bool(coco_lines_dataset):
    with pytest.raises(TypeError) as error:
        COCODataLoader(coco_lines_dataset, validation_fraction=True)
    assert error.type == TypeError


def test_coco_dataloader_validation_fraction_zero_float(coco_lines_dataset):
    with pytest.raises(ValueError) as error:
        COCODataLoader(coco_lines_dataset, validation_fraction=0.0)
    assert error.type == ValueError


def test_coco_dataloader_validation_fraction_one_float(coco_lines_dataset):
    with pytest.raises(ValueError) as error:
        COCODataLoader(coco_lines_dataset, validation_fraction=1.0)
    assert error.type == ValueError


def test_coco_dataloader_batch_size_zero(coco_lines_dataset):
    with pytest.raises(ValueError) as error:
        COCODataLoader(coco_lines_dataset, batch_size=0)
    assert error.type == ValueError


def test_coco_dataloader_batch_size_bool(coco_lines_dataset):
    with pytest.raises(TypeError) as error:
        COCODataLoader(coco_lines_dataset, batch_size=True)
    assert error.type == TypeError


def test_coco_dataloader_tiny_validation_fraction(tmp_path):
    dataset_dir = LineDataset(
        tmp_path / "small_lines", images_per_class=2, training_per_class=1,
    )
    loader = COCODataLoader(dataset_dir, split="validation", validation_fraction=0.01)
    assert len(loader) == 0


def test_line_dataset_zero_images_per_class(tmp_path):
    with pytest.raises(ValueError) as error:
        LineDataset(tmp_path / "lines", size=32, images_per_class=0, training_per_class=1)
    assert error.type == ValueError


def test_line_dataset_zero_training_per_class(tmp_path):
    with pytest.raises(ValueError) as error:
        LineDataset(tmp_path / "lines", size=32, images_per_class=2, training_per_class=0)
    assert error.type == ValueError


def test_line_dataset_training_count_exceeds_images(tmp_path):
    with pytest.raises(ValueError) as error:
        LineDataset(tmp_path / "lines", size=32, images_per_class=2, training_per_class=3)
    assert error.type == ValueError


def test_line_dataset_zero_min_aspect_ratio(tmp_path):
    with pytest.raises(ValueError) as error:
        LineDataset(
            tmp_path / "lines", size=32, images_per_class=2,
            training_per_class=1, min_aspect_ratio=0,
        )
    assert error.type == ValueError


def test_line_dataset_min_width_exceeds_max_width(tmp_path):
    with pytest.raises(ValueError) as error:
        LineDataset(
            tmp_path / "lines", size=32, images_per_class=2,
            training_per_class=1, min_line_width=4, max_line_width=3,
        )
    assert error.type == ValueError


def test_color_shape_dataset_zero_training_images(tmp_path):
    with pytest.raises(ValueError) as error:
        cnnt.ColorShapeDataset(tmp_path / "shapes", n_samples=0)
    assert error.type == ValueError


def test_color_shape_dataset_zero_test_images(tmp_path):
    with pytest.raises(ValueError) as error:
        cnnt.ColorShapeDataset(tmp_path / "shapes", n_test_samples=0)
    assert error.type == ValueError


def test_color_shape_dataset_size_one(tmp_path):
    with pytest.raises(ValueError) as error:
        cnnt.ColorShapeDataset(tmp_path / "shapes", size=1)
    assert error.type == ValueError


def test_color_shape_dataset_size_bool(tmp_path):
    with pytest.raises(TypeError) as error:
        cnnt.ColorShapeDataset(tmp_path / "shapes", size=True)
    assert error.type == TypeError


def test_cross_entropy_empty_batch():
    with pytest.raises(ValueError) as error:
        cnnt.CrossEntropyLoss()(np.empty((0, 2)), np.array([], dtype=int))
    assert str(error.value) == "Invalid value for 'logits shape': expected a non-empty (B, C) shape, got (0, 2)."


def test_cross_entropy_empty_classes():
    with pytest.raises(ValueError) as error:
        cnnt.CrossEntropyLoss()(np.empty((2, 0)), np.array([0, 0]))
    assert str(error.value) == "Invalid value for 'logits shape': expected a non-empty (B, C) shape, got (2, 0)."


def test_cross_entropy_one_dimensional_logits():
    with pytest.raises(ValueError) as error:
        cnnt.CrossEntropyLoss()(np.zeros(2), np.array([0]))
    assert str(error.value) == "Invalid value for 'logits shape': expected a non-empty (B, C) shape, got (2,)."


def test_cross_entropy_three_dimensional_logits():
    with pytest.raises(ValueError) as error:
        cnnt.CrossEntropyLoss()(np.zeros((2, 2, 2)), np.array([0, 1]))
    assert str(error.value) == "Invalid value for 'logits shape': expected a non-empty (B, C) shape, got (2, 2, 2)."


def test_cross_entropy_label_count_mismatch():
    with pytest.raises(ValueError) as error:
        cnnt.CrossEntropyLoss()(np.zeros((2, 2)), np.array([0]))
    assert str(error.value) == "Invalid value for 'labels shape': expected (2,), got (1,)."


def test_cross_entropy_invalid_class_index():
    with pytest.raises(ValueError) as error:
        cnnt.CrossEntropyLoss()(np.zeros((1, 2)), np.array([2]))
    assert str(error.value) == "Invalid value for 'labels': expected class indices between 0 and 1, got array([2])."


def test_conv_zero_input_channels():
    with pytest.raises(ValueError) as error:
        cnnt.Conv(C_in=0, C_out=1, filter_bank=np.ones((1, 1, 3, 3)))
    assert error.type == ValueError


def test_conv_boolean_output_channels():
    with pytest.raises(TypeError) as error:
        cnnt.Conv(C_in=1, C_out=True, filter_bank=np.ones((1, 1, 3, 3)))
    assert error.type == TypeError


def test_conv_zero_stride():
    with pytest.raises(ValueError) as error:
        cnnt.Conv(C_in=1, C_out=1, filter_bank=np.ones((1, 1, 3, 3)), stride=0)
    assert error.type == ValueError


def test_conv_negative_padding():
    with pytest.raises(ValueError) as error:
        cnnt.Conv(C_in=1, C_out=1, filter_bank=np.ones((1, 1, 3, 3)), padding=-1)
    assert error.type == ValueError


def test_max_pool_zero_window():
    with pytest.raises(ValueError) as error:
        cnnt.MaxPool(K=0)
    assert error.type == ValueError


def test_max_pool_zero_stride():
    with pytest.raises(ValueError) as error:
        cnnt.MaxPool(stride=0)
    assert error.type == ValueError


def test_mean_pool_zero_window():
    with pytest.raises(ValueError) as error:
        cnnt.MeanPool(K=0)
    assert error.type == ValueError


def test_mean_pool_zero_stride():
    with pytest.raises(ValueError) as error:
        cnnt.MeanPool(stride=0)
    assert error.type == ValueError


def test_max_pool_input_smaller_than_window():
    with pytest.raises(ValueError) as error:
        cnnt.MaxPool(K=3)(np.ones((1, 1, 2, 2)))
    assert error.type == ValueError


def test_mean_pool_input_smaller_than_window():
    with pytest.raises(ValueError) as error:
        cnnt.MeanPool(K=3)(np.ones((1, 1, 2, 2)))
    assert error.type == ValueError


def test_trainer_invalid_model(tmp_path):
    with pytest.raises(TypeError) as error:
        cnnt.TrainClassification(model=object(), dataset_dir=tmp_path)  # ty: ignore[invalid-argument-type]
    assert error.type == TypeError


def test_trainer_zero_epochs(tmp_path):
    with pytest.raises(ValueError) as error:
        cnnt.TrainClassification(model=cnnt.Network(), dataset_dir=tmp_path, num_epochs=0)
    assert error.type == ValueError


def test_trainer_boolean_epochs(tmp_path):
    with pytest.raises(ValueError) as error:
        cnnt.TrainClassification(model=cnnt.Network(), dataset_dir=tmp_path, num_epochs=True)
    assert error.type == ValueError


def test_trainer_zero_learning_rate(tmp_path):
    with pytest.raises(ValueError) as error:
        cnnt.TrainClassification(model=cnnt.Network(), dataset_dir=tmp_path, learning_rate=0)
    assert error.type == ValueError


def test_trainer_negative_weight_decay(tmp_path):
    with pytest.raises(ValueError) as error:
        cnnt.TrainClassification(model=cnnt.Network(), dataset_dir=tmp_path, weight_decay=-1)
    assert error.type == ValueError


def test_trainer_invalid_loss_function(tmp_path):
    with pytest.raises(TypeError) as error:
        cnnt.TrainClassification(
            model=cnnt.Network(), dataset_dir=tmp_path,
            loss_function=object(),  # ty: ignore[invalid-argument-type]
        )
    assert error.type == TypeError
