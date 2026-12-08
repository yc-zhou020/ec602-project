"""Loss functions for classification and regression networks."""

import numpy as np

from .error_message_template import format_type_error, format_value_error


class LossFunction:
    """Define the interface for a callable, batch-mean loss."""

    def __init__(self)->None:
        self.input_shape: tuple[int, ...] | None = None

    def forward(self, logits: np.ndarray | list | tuple, labels: np.ndarray | list | tuple)->float:
        raise NotImplementedError

    def backward(self)->np.ndarray:
        raise NotImplementedError

    def __call__(self, logits: np.ndarray | list | tuple, labels: np.ndarray | list | tuple)->float:
        return self.forward(logits, labels)

    def __repr__(self)->str:
        return type(self).__name__


class CrossEntropyLoss(LossFunction):
    """Compute mean cross-entropy from class costs shaped (B, C).

    Smaller logits indicate more likely classes. The internal Softmax uses
    exp(-logits); backward returns the gradient with respect to logits.
    """

    def forward(self, logits: np.ndarray | list | tuple,
                labels: np.ndarray | list | tuple)->float:
        if not isinstance(logits, np.ndarray):
            raise TypeError(format_type_error(
                "logits", logits, "a NumPy ndarray"
            ))
        if logits.ndim != 2 or 0 in logits.shape:
            raise ValueError(format_value_error(
                "logits shape", logits.shape, "a non-empty (B, C) shape"
            ))

        logits_array = logits
        labels_array = np.asarray(labels)
        batch_size, class_count = logits_array.shape
        if labels_array.shape != (batch_size,):
            raise ValueError(format_value_error(
                "labels shape", labels_array.shape, str((batch_size,))
            ))
        if (not np.issubdtype(labels_array.dtype, np.integer)
                or np.any((labels_array < 0) | (labels_array >= class_count))):
            raise ValueError(format_value_error(
                "labels", labels_array, f"class indices between 0 and {class_count - 1}"
            ))

        scores = -logits_array
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp_shifted = np.exp(shifted)
        normalizers = exp_shifted.sum(axis=1, keepdims=True)
        self.probabilities = exp_shifted / normalizers
        self.labels = labels_array.copy()
        self.input_shape = logits_array.shape
        rows = np.arange(len(labels_array))
        losses = np.log(normalizers[:, 0]) - shifted[rows, labels_array]
        return float(losses.mean())

    def backward(self)->np.ndarray:
        if self.input_shape is None:
            raise RuntimeError("Call forward before backward.")
        grad = self.probabilities.copy()
        grad[np.arange(len(self.labels)), self.labels] -= 1.0
        return -grad / len(self.labels)


class MSE(LossFunction):
    """Mean squared error for continuous predictions and targets.

    The first argument is the prediction array and the second is the target
    array. Both must have the same non-empty shape. The mean is over all
    elements, so backward() returns 2 * (prediction - target) / element count.
    """

    def forward(self, logits: np.ndarray | list | tuple,
                labels: np.ndarray | list | tuple)->float:
        predictions = np.asarray(logits, dtype=float)
        targets = np.asarray(labels, dtype=float)
        if predictions.shape != targets.shape:
            raise ValueError(format_value_error(
                "targets shape", targets.shape, str(predictions.shape)
            ))
        if predictions.size == 0:
            raise ValueError(format_value_error(
                "predictions size", predictions.size, "at least 1"
            ))
        self.difference = predictions - targets
        self.input_shape = predictions.shape
        return float(np.mean(self.difference ** 2))

    def backward(self)->np.ndarray:
        if self.input_shape is None:
            raise RuntimeError("Call forward before backward.")
        return 2.0 * self.difference / self.difference.size
