"""Steering and display functions for convolution kernels."""

from numbers import Real

import numpy as np

from .error_message_template import format_type_error, format_value_error


def steering_equation(g_x, g_y=None, theta: float = 0.0) -> np.ndarray:
    """Combine first-derivative bases along a specified direction.

    Use the directional derivative identity D_theta = cos(theta)*D_x +
    sin(theta)*D_y to synthesize an oriented filter from two fixed bases.
    In CV, this measures edge responses at arbitrary angles without storing
    a separate kernel for every orientation. By linearity, filtering with
    the combined kernel is equivalent to combining the two basis responses.

    Args:
        g_x: non-empty square two-dimensional basis kernel
        g_y: optional basis kernel of the same shape; when omitted, generated
            by rotating g_x counterclockwise by pi/2 using np.rot90
        theta: finite real direction angle in radians, 0 by default

    Returns:
        NumPy array cos(theta) * g_x + sin(theta) * g_y, with the input shape.
        Bases must be linearly independent and fit first-order angular
        structure on each radius: g_x = a*x + b*y, g_y = a*y - b*x.
        Coordinates use x rightward and y upward; positive angles are
        counterclockwise. Checks use rtol=1e-5 and atol=1e-8.
        Passing validates sampled angular structure, not arbitrary-angle
        agreement with an array interpolation method.
    """
    if isinstance(theta, bool) or not isinstance(theta, Real):
        raise TypeError(format_type_error("theta", theta, "a real number in radians"))
    if not np.isfinite(theta):
        raise ValueError(format_value_error("theta", theta, "a finite angle in radians"))

    g_x = np.asarray(g_x, dtype=float)
    if g_x.ndim != 2 or g_x.shape[0] < 1 or g_x.shape[0] != g_x.shape[1]:
        raise ValueError(format_value_error(
            "g_x shape", g_x.shape, "a non-empty square two-dimensional shape"
        ))
    g_y = np.rot90(g_x) if g_y is None else np.asarray(g_y, dtype=float)
    if g_x.shape != g_y.shape:
        raise ValueError(format_value_error(
            "g_y shape", g_y.shape, str(g_x.shape),
            reason="the two derivative bases must have the same shape",
        ))

    if not np.isfinite(g_x).all() or not np.isfinite(g_y).all():
        raise ValueError(format_value_error(
            "basis kernels", (g_x, g_y), "finite coefficients"
        ))

    size = g_x.shape[0]
    coordinates = np.arange(size, dtype=float) - (size - 1) / 2
    x, y = np.meshgrid(coordinates, -coordinates)
    # Integer doubled coordinates give exact radius groups for odd/even sizes.
    doubled = 2 * np.arange(size, dtype=np.int64) - (size - 1)
    x2, y2 = np.meshgrid(doubled, -doubled)
    radius_squared = x2 ** 2 + y2 ** 2
    for radius in np.unique(radius_squared):
        mask = radius_squared == radius
        if radius == 0:
            if (
                not np.allclose(g_x[mask], 0, rtol=1e-5, atol=1e-8)
                or not np.allclose(g_y[mask], 0, rtol=1e-5, atol=1e-8)
            ):
                raise ValueError(format_value_error(
                    "basis center coefficients", (g_x[mask], g_y[mask]), "zero",
                    reason="the center is fixed under rotation",
                ))
            continue

        design = np.column_stack([x[mask], y[mask]])
        a, b = np.linalg.lstsq(design, g_x[mask], rcond=None)[0]
        fitted_x = a * x[mask] + b * y[mask]
        fitted_y = a * y[mask] - b * x[mask]
        if not np.allclose(g_x[mask], fitted_x, rtol=1e-5, atol=1e-8):
            raise ValueError(format_value_error(
                "g_x angular coefficients", g_x[mask], "a*x + b*y on each radius",
                reason=f"first-order angular fit failed at squared radius {radius / 4}",
            ))
        if not np.allclose(g_y[mask], fitted_y, rtol=1e-5, atol=1e-8):
            raise ValueError(format_value_error(
                "g_y angular coefficients", g_y[mask], "a*y - b*x on each radius",
                reason=f"the 90-degree basis is inconsistent at squared radius {radius / 4}",
            ))

    basis = np.column_stack([g_x.ravel(), g_y.ravel()])
    rank = np.linalg.matrix_rank(basis)
    if rank != 2:
        raise ValueError(format_value_error(
            "basis rank", rank, "2",
            reason="the two basis kernels must be linearly independent",
        ))

    return np.cos(theta) * g_x + np.sin(theta) * g_y


def normalized_format(kernel: np.ndarray):
    """Recover stored gain and rounded integer coefficients for display.

    Args:
        kernel: array-like Kernel object with a gain attribute

    Returns:
        Tuple (gain, coefficient), where coefficient is an integer array.
        Rounding is suitable only when kernel * gain represents integers.
    """
    gain = kernel.gain
    coefficient = np.rint(np.asarray(kernel) * gain).astype(int)
    return gain, coefficient
