"""Kernel functions and filter definitions for CNN layers."""

from math import factorial
from numbers import Real

import numpy as np

from .error_message_template import format_type_error, format_value_error


class Kernel(np.ndarray):
    """Create a two-dimensional convolution kernel with display metadata.

    A kernel assigns weights to a local spatial neighborhood. Applying it to
    an image channel produces a response such as a smoothed intensity or an
    edge signal. This array stores the spatial coefficients; gain preserves
    a scaled-integer display convention for inspecting hand-designed filters.

    Args:
        values: non-empty square two-dimensional coefficient array
        gain: denominator used by the normalized display
        K: side length of the kernel

    Returns:
        Kernel with shape (K, K).
    """

    def __new__(cls,
                values: list | tuple | np.ndarray,
                *,
                gain: float | int,
                K: int)->Kernel:
        values = np.asarray(values, dtype=float)
        if values.ndim != 2:
            raise ValueError(format_value_error(
                "kernel dimensions", values.ndim, "2",
            ))
        if 0 in values.shape:
            raise ValueError(format_value_error(
                "kernel shape", values.shape, "non-empty dimensions",
            ))
        if values.shape[0] != values.shape[1]:
            raise ValueError(format_value_error(
                "kernel shape", values.shape, "equal height and width",
            ))
        kernel = values.view(cls)
        kernel.gain = gain
        kernel.K = K
        return kernel

    def __array_finalize__(self, source: np.ndarray | None)->None:
        """Preserve kernel metadata in NumPy-created views and results."""
        if source is None:
            return
        self.gain = getattr(source, "gain", None)
        self.K = getattr(source, "K", None)
        self.direction = getattr(source, "direction", None)

    def __str__(self)->str:
        gain, coefficient = normalized_format(self)
        return f"1/{gain:g} * \n {coefficient}"

    def __repr__(self)->str:
        return str(self)


def steering_equation(
    g_x: Kernel,
    g_y: Kernel | None = None,
    theta: float = 0.0,
    )->np.ndarray:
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

    g_x_array = np.asarray(g_x, dtype=float)
    if g_x_array.ndim != 2 or g_x_array.shape[0] < 1 or g_x_array.shape[0] != g_x_array.shape[1]:
        raise ValueError(format_value_error(
            "g_x shape", g_x_array.shape, "a non-empty square two-dimensional shape"
        ))
    g_y_array = np.rot90(g_x_array) if g_y is None else np.asarray(g_y, dtype=float)
    if g_x_array.shape != g_y_array.shape:
        raise ValueError(format_value_error(
            "g_y shape", g_y_array.shape, str(g_x_array.shape),
            reason="the two derivative bases must have the same shape",
        ))

    if not np.isfinite(g_x_array).all() or not np.isfinite(g_y_array).all():
        raise ValueError(format_value_error(
            "basis kernels", (g_x_array, g_y_array), "finite coefficients"
        ))

    size = g_x_array.shape[0]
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
                not np.allclose(g_x_array[mask], 0, rtol=1e-5, atol=1e-8)
                or not np.allclose(g_y_array[mask], 0, rtol=1e-5, atol=1e-8)
            ):
                raise ValueError(format_value_error(
                    "basis center coefficients", (g_x_array[mask], g_y_array[mask]), "zero",
                    reason="the center is fixed under rotation",
                ))
            continue

        design = np.column_stack([x[mask], y[mask]])
        a, b = np.linalg.lstsq(design, g_x_array[mask], rcond=None)[0]
        fitted_x = a * x[mask] + b * y[mask]
        fitted_y = a * y[mask] - b * x[mask]
        if not np.allclose(g_x_array[mask], fitted_x, rtol=1e-5, atol=1e-8):
            raise ValueError(format_value_error(
                "g_x angular coefficients", g_x_array[mask], "a*x + b*y on each radius",
                reason=f"first-order angular fit failed at squared radius {radius / 4}",
            ))
        if not np.allclose(g_y_array[mask], fitted_y, rtol=1e-5, atol=1e-8):
            raise ValueError(format_value_error(
                "g_y angular coefficients", g_y_array[mask], "a*y - b*x on each radius",
                reason=f"the 90-degree basis is inconsistent at squared radius {radius / 4}",
            ))

    basis = np.column_stack([g_x_array.ravel(), g_y_array.ravel()])
    rank = np.linalg.matrix_rank(basis)
    if rank != 2:
        raise ValueError(format_value_error(
            "basis rank", rank, "2",
            reason="the two basis kernels must be linearly independent",
        ))

    return np.cos(theta) * g_x_array + np.sin(theta) * g_y_array


def normalized_format(kernel: Kernel)->tuple[float | int, np.ndarray]:
    """Recover stored gain and rounded integer coefficients for display.

    Args:
        kernel: array-like Kernel object with a gain attribute

    Returns:
        Tuple (gain, coefficient), where coefficient is an integer array.
        Rounding is suitable only when kernel * gain represents integers.
    """
    gain = kernel.gain
    if gain is None:
        raise ValueError("kernel gain is missing")
    coefficient = np.rint(np.asarray(kernel) * gain).astype(int)
    return gain, coefficient


class Filter(np.ndarray):
    """Create a filter from explicitly supplied kernels.

    Stack one spatial kernel per input channel to define one output feature
    map. A convolution sums the kernels' responses across channels, allowing
    a feature detector to combine information from RGB components or earlier
    CNN features. The leading axis identifies the input channel being weighted.

    Args:
        C_in: number of kernels, which must match len(kernels)
        kernels: list of arrays with identical square two-dimensional shapes

    Returns:
        Filter with shape (C_in, K, K).
    """

    def __new__(
        cls,
        C_in: int,
        kernels: list[Kernel] | list[np.ndarray]
        )->Filter:

        if not isinstance(kernels, list):
            raise TypeError(format_type_error(
                "kernels", type(kernels).__name__, "a list"
            ))
        if not kernels:
            raise ValueError(format_value_error(
                "kernels count", len(kernels), "at least 1"
            ))
        if isinstance(C_in, bool) or not isinstance(C_in, int):
            raise TypeError(format_type_error("C_in", C_in, "an integer"))
        if C_in < 1:
            raise ValueError(format_value_error(
                "C_in", C_in, "a positive integer"
            ))
        if C_in != len(kernels):
            raise ValueError(format_value_error(
                "C_in", C_in, str(len(kernels))
            ))

        kernel_arrays = tuple(
            np.asarray(kernel, dtype=float) for kernel in kernels
        )
        kernel_shapes = tuple(kernel.shape for kernel in kernel_arrays)
        expected_kernel_shape = kernel_shapes[0]
        if (
            len(expected_kernel_shape) != 2
            or expected_kernel_shape[0] != expected_kernel_shape[1]
            or any(shape != expected_kernel_shape for shape in kernel_shapes)
        ):
            raise ValueError(format_value_error(
                "kernel shapes", kernel_shapes,
                "identical square two-dimensional shapes",
            ))

        values = np.asarray(kernel_arrays, dtype=float)

        return values.view(cls)
    

class FilterBank(np.ndarray):
    """Create a filter bank from explicitly supplied filters.

    Stack filters along an output-channel axis so one convolution can detect
    several visual patterns at once. Each filter combines all input channels
    into its own output feature map. This is the weight layout used by Conv
    to extract multiple edge, texture, or learned feature responses in parallel.

    Args:
        C_out: number of filters, which must match len(filters)
        filters: list of arrays with identical (C_in, K, K) shapes

    Returns:
        FilterBank with shape (C_out, C_in, K, K).
    """

    def __new__(
        cls,
        C_out: int,
        filters: list[Filter] | list[np.ndarray],
        )->FilterBank:

        if not isinstance(filters, list):
            raise TypeError(format_type_error(
                "filters", type(filters).__name__, "a list"
            ))
        if not filters:
            raise ValueError(format_value_error(
                "filters count", len(filters), "at least 1"
            ))
        if isinstance(C_out, bool) or not isinstance(C_out, int):
            raise TypeError(format_type_error("C_out", C_out, "an integer"))
        if C_out < 1:
            raise ValueError(format_value_error(
                "C_out", C_out, "a positive integer"
            ))
        if C_out != len(filters):
            raise ValueError(format_value_error(
                "C_out", C_out, str(len(filters))
            ))

        filter_arrays = tuple(
            np.asarray(filter_, dtype=float) for filter_ in filters
        )
        filter_shapes = tuple(filter_.shape for filter_ in filter_arrays)
        expected_filter_shape = filter_shapes[0]
        if (
            len(expected_filter_shape) != 3
            or expected_filter_shape[0] < 1
            or expected_filter_shape[1] < 1
            or expected_filter_shape[1] != expected_filter_shape[2]
            or any(shape != expected_filter_shape for shape in filter_shapes)
        ):
            raise ValueError(format_value_error(
                "filter shapes", filter_shapes,
                "identical non-empty (C_in, K, K) shapes",
            ))

        values = np.asarray(filter_arrays, dtype=float)

        return values.view(cls)


class Binomial(Kernel):
    """Create a normalized square kernel from binomial coefficients.

    Form the outer product of one-dimensional binomial weights to obtain a
    separable approximation to Gaussian smoothing. Weights sum to one to
    preserve constant intensity away from image boundaries. In CV, this
    suppresses fine-scale noise and provides low-pass filtering before
    downsampling to reduce aliasing.

    Args:
        K: positive integer kernel size, 3 by default

    Returns:
        Binomial kernel with shape (K, K) and coefficients summing to one.
    """

    def __new__(cls, K: int | None = 3)->Kernel:
        if isinstance(K, bool) or not isinstance(K, int):
            raise TypeError(format_type_error("K", K, "an integer"))
        if K <= 0:
            raise ValueError(format_value_error("K", K, "a positive integer"))
        coefficients = np.ones(K)
        for i in range(1, K):
            coefficients[i] = coefficients[i - 1] * (K - i) / i
        values = np.outer(coefficients, coefficients)
        gain = values.sum()
        return super().__new__(cls, values / gain, gain=gain, K=K)


class Box(Kernel):
    """Create a normalized square box kernel.

    Give every location weight 1/K**2 so filtering computes a local mean.
    This smooths intensity or feature variations while preserving constant
    values away from image boundaries. In CV, box filtering provides simple
    image blurring and local averaging for spatial aggregation.

    Args:
        K: positive integer kernel size, 3 by default

    Returns:
        Box kernel with shape (K, K) and equal coefficients summing to one.
    """

    def __new__(cls, K: int | None = 3)->Kernel:
        if isinstance(K, bool) or not isinstance(K, int):
            raise TypeError(format_type_error("K", K, "an integer"))
        if K <= 0:
            raise ValueError(format_value_error("K", K, "a positive integer"))
        values = np.ones((K, K))
        gain = values.sum()
        return super().__new__(cls, values / gain, gain=gain, K=K)


class RandKernel(Kernel):
    """Create a square kernel with He-normal random coefficients.

    Draw signed coefficients from a normal distribution with standard
    deviation sqrt(2 / (C_in * K * K)) for a ReLU convolution.

    Args:
        K: positive integer kernel size, 3 by default
        C_in: number of input channels contributing to one output channel
        seed: optional seed for reproducible random values

    Returns:
        RandKernel with shape (K, K).
    """

    def __new__(cls, K: int = 3, *, C_in: int = 1, seed: int | None = None)->Kernel:
        if isinstance(K, bool) or not isinstance(K, int):
            raise TypeError(format_type_error("K", K, "an integer"))
        if K <= 0:
            raise ValueError(format_value_error("K", K, "a positive integer"))

        rng = np.random.default_rng(seed)
        values = rng.normal(0.0, np.sqrt(2 / (C_in * K * K)), size=(K, K))
        return super().__new__(cls, values, gain=1, K=K)

    def __str__(self)->str:
        return np.array2string(np.asarray(self))


class Gabor(Kernel):
    """Create a real, zero-mean Gabor filter.

    Multiply a sinusoidal carrier by a Gaussian envelope to select a local
    orientation and spatial frequency. In CV, this reveals oriented textures,
    ridges, and repeated patterns at a chosen scale. Subtracting the sampled
    kernel mean removes its response to constant intensity away from image
    boundaries, emphasizing local structure instead of overall brightness.

    Args:
        K: odd positive integer kernel size, 7 by default
        sigma: positive Gaussian envelope standard deviation
        theta: orientation in radians
        wavelength: positive sinusoidal wavelength
        gamma: positive spatial aspect ratio
        phase: phase offset in radians

    Returns:
        Gabor kernel with shape (K, K) and approximately zero coefficient sum.
    """

    def __new__(
        cls,
        K: int = 7,
        *,
        sigma: float = 2.0,
        theta: float = 0.0,
        wavelength: float = 4.0,
        gamma: float = 1.0,
        phase: float = 0.0,
        )->Kernel:
        if isinstance(K, bool) or not isinstance(K, int):
            raise TypeError(format_type_error("K", K, "an integer"))
        if K < 1 or K % 2 == 0:
            raise ValueError(format_value_error(
                "K", K, "a positive odd integer",
                reason="a centered Gabor kernel requires a unique center",
            ))
        if isinstance(sigma, bool) or not isinstance(sigma, Real):
            raise TypeError(format_type_error("sigma", sigma, "a real number"))
        if sigma <= 0:
            raise ValueError(format_value_error(
                "sigma", sigma, "a positive real number"
            ))
        if isinstance(wavelength, bool) or not isinstance(wavelength, Real):
            raise TypeError(format_type_error("wavelength", wavelength, "a real number"))
        if wavelength <= 0:
            raise ValueError(format_value_error(
                "wavelength", wavelength, "a positive real number"
            ))
        if isinstance(gamma, bool) or not isinstance(gamma, Real):
            raise TypeError(format_type_error("gamma", gamma, "a real number"))
        if gamma <= 0:
            raise ValueError(format_value_error(
                "gamma", gamma, "a positive real number"
            ))
        if isinstance(theta, bool) or not isinstance(theta, Real):
            raise TypeError(format_type_error(
                "theta", theta, "a real number in radians"
            ))
        if isinstance(phase, bool) or not isinstance(phase, Real):
            raise TypeError(format_type_error(
                "phase", phase, "a real number in radians"
            ))

        coordinates = np.arange(K, dtype=float) - K // 2
        x, y = np.meshgrid(coordinates, coordinates)
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        x_rotated = x * cos_theta + y * sin_theta
        y_rotated = -x * sin_theta + y * cos_theta

        envelope = np.exp(
            -(x_rotated ** 2 + gamma ** 2 * y_rotated ** 2)
            / (2 * sigma ** 2)
        )
        carrier = np.cos(2 * np.pi * x_rotated / wavelength + phase)
        values = envelope * carrier
        values -= values.mean()

        return super().__new__(cls, values, gain=1, K=K)

    def __str__(self)->str:
        return np.array2string(np.asarray(self))


class SobelFeldman(Kernel):
    """Create an unnormalized Sobel-Feldman derivative kernel.

    Combine a finite difference along one axis with binomial smoothing along
    the perpendicular axis to measure directional intensity changes while
    reducing sensitivity to noise. In CV, x and y responses identify edges
    and can be combined into gradient magnitude and orientation maps.

    Args:
        K: integer kernel size of at least 2, 3 by default
        direction: derivative direction, either "x" or "y"

    Returns:
        SobelFeldman kernel with shape (K, K).
    """

    def __str__(self)->str:
        _, coefficient = normalized_format(self)
        return str(coefficient)

    def __new__(cls, K: int = 3, *, direction: str = "x")->Kernel:
        if isinstance(K, bool) or not isinstance(K, int):
            raise TypeError(format_type_error("K", K, "an integer"))
        if K < 2:
            raise ValueError(format_value_error("K", K, "an integer at least 2"))
        if not isinstance(direction, str):
            raise TypeError(format_type_error("direction", direction, "a string"))
        if direction not in ("x", "y"):
            raise ValueError(format_value_error(
                "direction", direction, "'x' or 'y'"
            ))

        binomial_kernel = np.array([1, 1])
        derivative_kernel = np.array([1, -1])

        smoothing = binomial_kernel.copy()
        derivative = derivative_kernel.copy()
        for _ in range(K - 2):
            smoothing = np.convolve(smoothing, binomial_kernel)
            derivative = np.convolve(derivative, binomial_kernel)

        if direction == "x":
            values = np.outer(smoothing, derivative)
        else:
            values = np.outer(-derivative, smoothing)

        kernel = super().__new__(cls, values, gain=1, K=K)
        kernel.direction = direction
        return kernel


class Laplacian(Kernel):
    """Create a high-order centered-difference Laplacian kernel.

    Approximate the sum of second spatial derivatives, d2I/dx2 + d2I/dy2,
    to highlight rapid intensity changes without selecting one derivative
    direction. In CV, Laplacian responses support edge analysis and image
    sharpening. Larger kernels provide higher-order finite-difference
    approximations to the continuous operator.

    Args:
        K: odd integer kernel size of at least 3, 3 by default

    Returns:
        Laplacian kernel with shape (K, K) and accuracy order K - 1.
    """

    def __new__(cls, K: int = 3)->Kernel:
        if isinstance(K, bool) or not isinstance(K, int):
            raise TypeError(format_type_error("K", K, "an integer"))
        if K < 3 or K % 2 == 0:
            raise ValueError(format_value_error(
                "K", K, "an odd integer at least 3"
            ))

        values = np.zeros((K, K))
        m = (K - 1) // 2
        factorial_m_squared = factorial(m) ** 2

        coefficients = np.zeros(m + 1)
        for r in range(1, m + 1):
            coefficients[r] = (
                2 * (-1) ** (r + 1) * factorial_m_squared
                / (r ** 2 * factorial(m - r) * factorial(m + r))
            )
        coefficients[0] = -2 * coefficients[1:].sum()

        values[m, m] = 2 * coefficients[0]
        for r in range(1, m + 1):
            values[m, m - r] = coefficients[r]
            values[m, m + r] = coefficients[r]
            values[m - r, m] = coefficients[r]
            values[m + r, m] = coefficients[r]

        return super().__new__(cls, values, gain=1, K=K)

    def __str__(self)->str:
        return np.array2string(np.asarray(self))
