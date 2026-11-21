"""Full-batch or mini-batch gradient descent for classification networks."""

import numpy as np

from .error_message_template import format_type_error, format_value_error
from .loss_function import CrossEntropyLoss, LossFunction
from .layers import Layer, SoftMax


def Train(
    model, images, labels, *,
    num_epochs = 5, learning_rate = 0.5,
    weight_decay = 0.001,
    loss_function = None,
    batch_size = None, shuffle = True, seed = None,
    freeze = None,
    test_images = None,
    test_labels = None,
):
    """Train in place with gradient descent and return epoch loss/accuracy.

    Learn image-classification parameters by minimizing the selected mean
    loss over labeled examples. Backpropagation applies the chain rule to
    compute parameter gradients, and gradient descent moves parameters in
    the opposite direction with learning_rate controlling the step size.
    L2 weight decay additionally pulls trainable weights toward zero to
    discourage large coefficients. Frozen layers still transmit gradients,
    allowing later layers to adapt to fixed visual features.

    Args:
        model: classification model with expand_layers and step methods; its
            final layer must be SoftMax and its output must be class probabilities
        images: training image array with a non-empty sample dimension matching
            labels; must support indexing by an array of sample indices
        labels: one-dimensional integer array of training class indices in
            [0, num_classes)
        num_epochs: number of training epochs, 5 by default; must be positive
        learning_rate: positive gradient descent step size, 0.5 by default
        weight_decay: non-negative L2 weight decay coefficient, 0.001 by default
        loss_function: LossFunction instance. None creates a fresh
            CrossEntropyLoss. Calling it with (probabilities, labels) returns
            the mean loss and caches forward state; backward() returns the
            gradient with respect to probabilities, with the same shape.
            Used for both training and test loss. Custom losses subclass
            LossFunction and implement forward and backward.
        batch_size: positive integer number of samples per batch; when None,
            the whole training dataset is used, None by default
        shuffle: whether to shuffle training samples each epoch, True by default
        seed: seed for the random generator used to shuffle training samples,
            None by default
        freeze: layer or iterable of layers to freeze for this call, e.g.
            [model[0][1], model[2]]; nested networks are frozen recursively.
            Gradients still propagate, but weights and biases are not updated
            or decayed. None freezes no layers.
        test_images: optional test image array with a non-empty sample dimension
            matching test_labels; must be provided together with test_labels
        test_labels: optional one-dimensional integer array of test class indices
            in [0, num_classes); must be provided together with test_images

    Returns:
        Dictionary containing per-epoch lists under loss and accuracy, with
        test_loss and test_accuracy included when test data is provided.
        Training metrics use predictions before each batch update and are
        weighted by sample count. Test metrics are measured after each epoch
        without parameter updates. Loss excludes the L2 penalty, and all
        accuracies are fractions in [0, 1]. The model is trained in place.
    """
    if loss_function is None:
        loss_function = CrossEntropyLoss()
    if not isinstance(loss_function, LossFunction):
        raise TypeError(format_type_error(
            "loss_function", loss_function,
            "a LossFunction instance",
        ))
    if len(labels) == 0 or len(images) != len(labels):
        raise ValueError(format_value_error(
            "images/labels lengths",
            (len(images), len(labels)),
            "equal non-zero lengths",
        ))
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(format_value_error(
            "labels shape/dtype",
            (labels.shape, labels.dtype),
            "a one-dimensional integer array",
        ))
    if num_epochs < 1:
        raise ValueError(format_value_error("num_epochs", num_epochs, "a positive integer"))
    if learning_rate <= 0:
        raise ValueError(format_value_error("learning_rate", learning_rate, "a positive number"))
    if weight_decay < 0:
        raise ValueError(format_value_error("weight_decay", weight_decay, "a non-negative number"))
    if (test_images is None) != (test_labels is None):
        raise ValueError(format_value_error(
            "test_images/test_labels",
            (test_images is not None, test_labels is not None),
            "both values provided or both values omitted",
        ))
    if test_labels is not None:
        if len(test_labels) == 0 or len(test_images) != len(test_labels):
            raise ValueError(format_value_error(
                "test_images/test_labels lengths",
                (len(test_images), len(test_labels)),
                "equal non-zero lengths",
            ))
        if test_labels.ndim != 1 or not np.issubdtype(test_labels.dtype, np.integer):
            raise ValueError(format_value_error(
                "test_labels shape/dtype",
                (test_labels.shape, test_labels.dtype),
                "a one-dimensional integer array",
            ))

    if batch_size is None:
        batch_size = len(labels)
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(format_value_error("batch_size", batch_size, "a positive integer"))
    rng = np.random.default_rng(seed)

    layers = list(model.expand_layers())
    if not layers or not isinstance(layers[-1], SoftMax):
        final_layer = type(layers[-1]).__name__ if layers else None
        raise ValueError(format_value_error(
            "model final layer", final_layer, "SoftMax"
        ))
    frozen_layers = set()
    if freeze is not None:
        if isinstance(freeze, Layer):
            freeze = (freeze,)
        for layer in freeze:
            children = layer.expand_layers() if hasattr(layer, "expand_layers") else (layer,)
            frozen_layers.update(id(child) for child in children)

    history = {"loss": [], "accuracy": []}
    if test_labels is not None:
        history["test_loss"] = []
        history["test_accuracy"] = []
    for epoch in range(1, num_epochs + 1):
        indices = np.arange(len(labels))
        if shuffle:
            indices = rng.permutation(len(labels))
        total_loss = 0.0
        correct = 0
        for start in range(0, len(labels), batch_size):
            batch_indices = indices[start:start + batch_size]
            batch_images = images[batch_indices]
            batch_labels = labels[batch_indices]
            count = len(batch_labels)
            probabilities = model(batch_images)
            num_classes = probabilities.shape[1]
            for n in range(count):
                if batch_labels[n] < 0 or batch_labels[n] >= num_classes:
                    raise ValueError(format_value_error(
                        "label index", batch_labels[n], f"an integer in [0, {num_classes})"
                    ))
                if np.argmax(probabilities[n]) == batch_labels[n]:
                    correct += 1
            loss = loss_function(probabilities, batch_labels)
            total_loss += loss * count
            grad = np.asarray(loss_function.backward())
            if grad.shape != probabilities.shape:
                raise ValueError(format_value_error(
                    "loss gradient shape", grad.shape, str(probabilities.shape)
                ))
            for layer in reversed(layers):
                grad = layer.backward(grad)
            for layer in layers:
                if id(layer) not in frozen_layers:
                    layer.step(learning_rate=learning_rate, weight_decay=weight_decay)
        epoch_loss = total_loss / len(labels)
        history["loss"].append(epoch_loss)
        history["accuracy"].append(correct / len(labels))
        if test_labels is not None:
            test_total_loss = 0.0
            test_correct = 0
            for start in range(0, len(test_labels), batch_size):
                batch_images = test_images[start:start + batch_size]
                batch_labels = test_labels[start:start + batch_size]
                probabilities = model(batch_images)
                for n in range(len(batch_labels)):
                    if batch_labels[n] < 0 or batch_labels[n] >= probabilities.shape[1]:
                        raise ValueError(format_value_error(
                            "test label index",
                            batch_labels[n],
                            f"an integer in [0, {probabilities.shape[1]})",
                        ))
                    if np.argmax(probabilities[n]) == batch_labels[n]:
                        test_correct += 1
                test_total_loss += loss_function(
                    probabilities, batch_labels,
                ) * len(batch_labels)
            history["test_loss"].append(test_total_loss / len(test_labels))
            history["test_accuracy"].append(test_correct / len(test_labels))
        message = f"Epoch {epoch}/{num_epochs} | Training loss: {epoch_loss:.4f}"
        if test_labels is not None:
            message += f" | Test accuracy: {history['test_accuracy'][-1]:.2%}"
        print(message)
    return history
