"""Loss functions for classification networks."""

from numbers import Real

import numpy as np

from .error_message_template import format_type_error, format_value_error


class LossFunction:
    """Define the interface for a callable, batch-mean loss.

    Call loss(predictions, labels) or forward(predictions, labels) to compute
    a scalar and cache the inputs. Then backward() returns the gradient with
    respect to those predictions, including the batch-mean scaling. Like
    Layer, an instance stores only the most recent forward state.
    """

    def __init__(self):
        self.input_shape = None

    def forward(self, predictions, labels):
        raise NotImplementedError

    def backward(self):
        raise NotImplementedError

    def __call__(self, predictions, labels):
        return self.forward(predictions, labels)

    def __repr__(self):
        return type(self).__name__

    def loss_function_helper_require_forward(self):
        """Reject backward before a successful forward call."""
        if self.input_shape is None:
            raise RuntimeError("Call forward before backward.")


def loss_function_helper_real_array(value, name):
    """Validate a finite real numeric array without coercing its dtype."""
    try:
        array = np.asarray(value)
    except ValueError as exc:
        raise ValueError(format_value_error(name, value, "a rectangular numeric array")) from exc
    if array.dtype.kind not in "iuf":
        raise TypeError(format_type_error(name, value, "a real numeric array"))
    if not np.isfinite(array).all():
        raise ValueError(format_value_error(name, value, "finite values"))
    return array


def loss_function_helper_score_matrix(values, name):
    """Validate a non-empty (B, C) matrix of real scores."""
    values = loss_function_helper_real_array(values, name)
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError(format_value_error(
            f"{name} shape", values.shape, "a non-empty (B, C) shape"
        ))
    with np.errstate(over="ignore"):
        values = values.astype(float, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(format_value_error(name, values, "finite values representable as float"))
    return values


def loss_function_helper_probability_matrix(values, name):
    """Validate probabilities without clipping or renormalizing them."""
    values = loss_function_helper_score_matrix(values, name)
    if np.any((values < 0) | (values > 1)):
        raise ValueError(format_value_error(name, values, "probabilities in [0, 1]"))
    if not np.allclose(values.sum(axis=1), 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError(format_value_error(
            f"{name} row sums", values.sum(axis=1), "one per sample"
        ))
    return values


def loss_function_helper_class_indices(labels, shape):
    """Validate one integer class index per sample."""
    labels = loss_function_helper_real_array(labels, "labels")
    if labels.shape != (shape[0],):
        raise ValueError(format_value_error("labels shape", labels.shape, str((shape[0],))))
    if labels.dtype.kind not in "iu":
        raise TypeError(format_type_error("labels", labels, "integer class indices"))
    if np.any((labels < 0) | (labels >= shape[1])):
        raise ValueError(format_value_error(
            "labels", labels, f"class indices in [0, {shape[1]})"
        ))
    return labels


def loss_function_helper_target_distribution(targets, shape):
    """Accept class indices or a matching matrix of target probabilities."""
    targets = loss_function_helper_real_array(targets, "targets")
    if targets.ndim == 1:
        labels = loss_function_helper_class_indices(targets, shape)
        distribution = np.zeros(shape)
        distribution[np.arange(shape[0]), labels] = 1.0
        return distribution
    if targets.shape != shape:
        raise ValueError(format_value_error(
            "targets shape", targets.shape, f"{shape} or {(shape[0],)}"
        ))
    return loss_function_helper_probability_matrix(targets, "targets")


def hinge_loss_helper_components(scores, labels, margin):
    """Validate hinge inputs and select the strongest incorrect class."""
    scores = loss_function_helper_score_matrix(scores, "scores")
    if scores.shape[1] < 2:
        raise ValueError(format_value_error("scores classes", scores.shape[1], "at least two"))
    labels = loss_function_helper_class_indices(labels, scores.shape)
    margin = hinge_loss_helper_margin(margin)
    rows = np.arange(len(labels))
    incorrect = scores.copy()
    incorrect[rows, labels] = -np.inf
    competitors = np.argmax(incorrect, axis=1)
    losses = np.maximum(0.0, margin + scores[rows, competitors] - scores[rows, labels])
    return scores, labels, competitors, losses


def hinge_loss_helper_margin(margin):
    """Validate and convert the required score gap."""
    if isinstance(margin, (bool, np.bool_)) or not isinstance(margin, Real):
        raise TypeError(format_type_error("margin", margin, "a real number"))
    try:
        margin = float(margin)
    except OverflowError as exc:
        raise ValueError(format_value_error(
            "margin", margin, "a finite non-negative number representable as float"
        )) from exc
    if not np.isfinite(margin) or margin < 0:
        raise ValueError(format_value_error("margin", margin, "a finite non-negative number"))
    return margin


class CrossEntropyLoss(LossFunction):
    """Calculate mean negative log probability of the labeled classes.

    forward(probabilities, labels) accepts a non-empty (B, C) probability
    matrix and integer class indices (B,). Probabilities are floored at the
    smallest positive normal float for the logarithm and gradient denominator.
    backward() returns dL/dp, with -1/(B*p) at the labeled classes and zero
    elsewhere. It does not include the derivative of a preceding SoftMax.
    """

    def forward(self, probabilities, labels):
        probabilities = loss_function_helper_probability_matrix(probabilities, "probabilities")
        labels = loss_function_helper_class_indices(labels, probabilities.shape)
        selected = probabilities[np.arange(len(labels)), labels]
        self.selected_probabilities = np.maximum(selected, np.finfo(float).tiny)
        self.labels = labels.copy()
        self.input_shape = probabilities.shape
        return float(-np.log(self.selected_probabilities).mean())

    def backward(self):
        self.loss_function_helper_require_forward()
        grad = np.zeros(self.input_shape)
        grad[np.arange(len(self.labels)), self.labels] = (
            -1.0 / self.selected_probabilities / len(self.labels)
        )
        return grad


class HingeLoss(LossFunction):
    """Calculate mean multiclass hinge loss against the strongest competitor.

    Args:
        margin: finite non-negative required score gap, 1.0 by default.

    forward(scores, labels) accepts finite scores (B, C), C >= 2, and
    integer class indices (B,). Higher scores are preferred. Raw scores or
    probabilities can be used; no normalization is applied. backward() returns
    dL/dscores with batch-mean scaling. At zero loss the subgradient is zero;
    tied competitors use the first maximum.
    """

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = hinge_loss_helper_margin(margin)

    def forward(self, scores, labels):
        scores, labels, competitors, losses = hinge_loss_helper_components(
            scores, labels, self.margin,
        )
        self.labels = labels.copy()
        self.competitors = competitors
        self.losses = losses
        self.input_shape = scores.shape
        return float(losses.mean())

    def backward(self):
        self.loss_function_helper_require_forward()
        grad = np.zeros(self.input_shape)
        rows = np.flatnonzero(self.losses > 0)
        grad[rows, self.competitors[rows]] = 1.0 / len(self.labels)
        grad[rows, self.labels[rows]] = -1.0 / len(self.labels)
        return grad


class BrierLoss(LossFunction):
    """Calculate mean squared distance between class distributions.

    forward(probabilities, labels) accepts probabilities (B, C) and either
    integer class indices (B,) or target distributions (B, C). Probability
    rows must sum to one (rtol=1e-6, atol=1e-8). The loss sums over classes
    and averages over samples. backward() returns 2*(p-q)/B.
    """

    def forward(self, probabilities, labels):
        probabilities = loss_function_helper_probability_matrix(probabilities, "probabilities")
        targets = loss_function_helper_target_distribution(labels, probabilities.shape)
        self.difference = probabilities - targets
        self.input_shape = probabilities.shape
        return float(np.sum(self.difference ** 2, axis=1).mean())

    def backward(self):
        self.loss_function_helper_require_forward()
        return 2.0 * self.difference / self.input_shape[0]


class KLDivergence(LossFunction):
    """Calculate mean D_KL(target || prediction), using natural logarithms.

    forward(probabilities, targets) accepts probabilities (B, C) and either
    target distributions (B, C) or integer class indices (B,). Probability
    rows must sum to one (rtol=1e-6, atol=1e-8). Zero targets contribute zero;
    a positive target with a zero prediction produces infinite loss.
    backward() returns -q/(B*p) where q > 0 and zero elsewhere, raising
    ValueError if a positive target has a zero prediction.
    """

    def forward(self, probabilities, targets):
        probabilities = loss_function_helper_probability_matrix(probabilities, "probabilities")
        targets = loss_function_helper_target_distribution(targets, probabilities.shape)
        self.probabilities = probabilities.copy()
        self.targets = targets.copy()
        self.input_shape = probabilities.shape
        positive = self.targets > 0
        if np.any(self.probabilities[positive] == 0):
            return float("inf")
        terms = self.targets[positive] * (
            np.log(self.targets[positive]) - np.log(self.probabilities[positive])
        )
        return float(terms.sum() / self.input_shape[0])

    def backward(self):
        self.loss_function_helper_require_forward()
        if np.any((self.targets > 0) & (self.probabilities == 0)):
            raise ValueError(format_value_error(
                "probabilities", self.probabilities,
                "positive probabilities wherever targets are positive",
                reason="the KL gradient is not finite at a zero prediction for a positive target",
            ))
        grad = np.zeros(self.input_shape)
        np.divide(-self.targets, self.probabilities, out=grad, where=self.targets > 0)
        return grad / self.input_shape[0]
