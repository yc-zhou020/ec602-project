"""Filter definitions for CNN layers."""

from math import factorial
from numbers import Real

import numpy as np

from .error_message_template import format_type_error, format_value_error
from .kernel_function import normalized_format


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

    def __new__(cls, values, *, gain, K):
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

    def __array_finalize__(self, source):
        """Preserve kernel metadata in NumPy-created views and results."""
        if source is None:
            return
        self.gain = getattr(source, "gain", None)
        self.K = getattr(source, "K", None)
        self.direction = getattr(source, "direction", None)

    def __str__(self):
        gain, coefficient = normalized_format(self)
        return f"1/{gain:g} * \n {coefficient}"

    def __repr__(self):
        return str(self)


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
        kernels: list,
    ):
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
        filters: list,
    ):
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

    def __new__(cls, K: int | None = 3):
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

    def __new__(cls, K: int | None = 3):
        if isinstance(K, bool) or not isinstance(K, int):
            raise TypeError(format_type_error("K", K, "an integer"))
        if K <= 0:
            raise ValueError(format_value_error("K", K, "a positive integer"))
        values = np.ones((K, K))
        gain = values.sum()
        return super().__new__(cls, values / gain, gain=gain, K=K)


class RandKernel(Kernel):
    """Create a normalized square kernel with random coefficients.

    Draw non-negative spatial weights and normalize their sum to one, giving
    a random weighted neighborhood average. This offers a reproducible
    baseline for comparing hand-designed filters or exploring how different
    local weights affect image responses; it does not encode a chosen edge
    orientation or texture frequency.

    Args:
        K: positive integer kernel size, 3 by default
        seed: optional seed for reproducible random values

    Returns:
        RandKernel with shape (K, K) and coefficients summing to one.
    """

    def __new__(cls, K: int = 3, *, seed: int | None = None):
        if isinstance(K, bool) or not isinstance(K, int):
            raise TypeError(format_type_error("K", K, "an integer"))
        if K <= 0:
            raise ValueError(format_value_error("K", K, "a positive integer"))

        rng = np.random.default_rng(seed)
        values = rng.random((K, K))
        gain = values.sum()
        return super().__new__(cls, values / gain, gain=gain, K=K)

    def __str__(self):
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
    ):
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

    def __str__(self):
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

    def __str__(self):
        _, coefficient = normalized_format(self)
        return str(coefficient)

    def __new__(cls, K: int = 3, *, direction: str = "x"):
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

    def __new__(cls, K: int = 3):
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

    def __str__(self):
        return np.array2string(np.asarray(self))
