"""Basic NumPy CNN layers and their backward computations.

- X_out = layer(X_in), where X_in is the input and X_out is the output.
"""

from collections.abc import Iterator

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .error_message_template import format_type_error, format_value_error
from .filter_bank import Binomial


class Layer:
    """Define the common interface for composable CNN operations.

    A layer maps inputs to outputs in forward and uses the chain rule in
    backward to propagate loss gradients to its inputs. Trainable layers
    implement step to update their parameters. This shared interface lets
    convolutions, activations, and pooling form one image-processing network.
    """

    def input_channel(self)->int | None:
        return None
        
    def output_channel(self)->int | None:
        return None

    def forward(self, X_in:np.ndarray)->np.ndarray:
        raise NotImplementedError

    def backward(self, grad:np.ndarray)->np.ndarray:
        raise NotImplementedError
    
    def step(self, learning_rate:float, weight_decay:float = 0.0)->None:
        """Parameter-free layers have nothing to update."""

    def train(self, mode:bool | None=True)->Layer:
        """Set training mode when a layer has mode-dependent behavior."""
        return self

    def eval(self)->Layer:
        """Select evaluation mode."""
        return self.train(False)

    def __call__(self, X_in:np.ndarray)->np.ndarray:
        X_out = self.forward(X_in)
        self.input_shape = X_in.shape
        self.output_shape = X_out.shape
        return X_out
    
    def __repr__(self)->str:
        return f"{type(self).__name__}"


class Network(Layer):

    def __init__(self, *layers:Layer)->None:
        """Create a sequential network from layers.

        Args:
            *layers: layers evaluated in the supplied order

        Returns:
            A nested layer.
        """
        self.layers = layers

    def __len__(self)->int:
        """Return the number of direct child layers.

        A nested Network counts as one child.
        """      
        return len(self.layers)

    def __getitem__(self, index:int)->Layer:
        """Return a direct child layer by index."""
        return self.layers[index]

    def expand_layers(self)->Iterator[Layer]:
        """Yield non-Network layers recursively in execution order."""
        for layer in self.layers:
            if isinstance(layer, Network):
                yield from layer.expand_layers()
            else:
                yield layer

    def forward(self, X_in:np.ndarray)->np.ndarray:
        X_out = X_in
        for layer in self.layers:
            X_out = layer(X_out)
        return X_out

    def backward(self, grad:np.ndarray)->np.ndarray:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def step(self, learning_rate:float, weight_decay:float=0.0)->None:
        """Apply gradient descent to every trainable layer."""
        if weight_decay < 0:
            raise ValueError(format_value_error(
                "weight_decay", weight_decay, "a non-negative number"
            ))
        for layer in self.layers:
            layer.step(learning_rate, weight_decay)

    def train(self, mode:bool | None=True)->Network:
        for layer in self.layers:
            layer.train(mode)
        return self


class Conv(Layer):
    """Create a convolution layer from an explicit filter bank.

    Each output is a weighted sum of a local image patch across input
    channels, plus a bias. The same filter weights are shared across spatial
    positions, so a learned pattern can be detected throughout an image with
    fewer parameters than a fully connected spatial mapping. In CV, these
    responses represent features such as edges, textures, and object parts.
    Patches are correlated with the weights without flipping the kernels.

    Args:
        C_in: number of input channels
        C_out: number of output channels, 1 by default
        filter_bank: required weights with shape (C_out, C_in, K, K)
        stride: kernel step size, 1 by default
        padding: zero-padding width; defaults to K // 2
        initial_bias: optional bias with shape (C_out,); defaults to zeros

    Returns:
        Conv mapping square inputs (B, C_in, H, H) to (B, C_out, N, N),
        where N = (H + 2 * padding - K) // stride + 1.
    """

    def __init__(
        self, 
        C_in: int,
        C_out: int = 1,
        *,
        filter_bank: np.ndarray,
        stride: int = 1, 
        padding: int | None = None, 
        initial_bias: np.ndarray | None = None,
    )->None:
        """Initialize a convolution layer

        Args:
            C_in: number of input channels
            C_out: number of output channels
            filter_bank: initial weight, shape is (C_out, C_in, K, K)
            stride: kernel step size
            padding: size of zero padding, use half the kernel size if None
            initial_bias: initial bias, shape is (C_out,)

        """
        w = filter_bank
        b = initial_bias

        for name, value in (("C_in", C_in), ("C_out", C_out)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(format_type_error(name, value, "an integer"))
            if value < 1:
                raise ValueError(format_value_error(name, value, "a positive integer"))
        if isinstance(stride, bool) or not isinstance(stride, int):
            raise TypeError(format_type_error("stride", stride, "an integer"))
        if padding is not None and (
            isinstance(padding, bool) or not isinstance(padding, int)
        ):
            raise TypeError(format_type_error("padding", padding, "an integer or None"))
        if stride < 1:
            raise ValueError(format_value_error("stride", stride, "a positive integer"))
        if padding is not None and padding < 0:
            raise ValueError(format_value_error("padding", padding, "a non-negative integer"))
        w = np.array(w, dtype=float, copy=True)
        if w.ndim != 4 or w.shape[2] != w.shape[3] or w.shape[2] < 1:
            raise ValueError(format_value_error(
                "filter_bank shape", w.shape,
                "a four-dimensional shape with square, non-empty kernels",
            ))
        kernel_size = w.shape[2]
        shape = (C_out, C_in, kernel_size, kernel_size)
        if w.shape != shape:
            raise ValueError(format_value_error("filter_bank shape", w.shape, str(shape)))
        self.w = w

        if padding is None:
            padding = kernel_size // 2
        self.stride = stride
        self.padding = padding

        if b is None:
            self.b = np.zeros(C_out)
        else:
            if b.shape != (C_out,):
                raise ValueError(format_value_error(
                    "initial_bias shape", b.shape, str((C_out,))
                ))
            self.b = np.array(b, dtype=float, copy=True)

    def forward(self, X_in:np.ndarray)->np.ndarray:
        self.input_shape = X_in.shape
        if len(self.input_shape) != 4:
            raise ValueError(format_value_error(
                "input shape", self.input_shape, "(B, C, H, W)"
            ))
        batch, channels, height, width = self.input_shape
        if height < 1 or width < 1:
            raise ValueError(format_value_error(
                "input spatial shape", (height, width), "positive height and width"
            ))
        if height != width:
            raise ValueError(format_value_error(
                "input spatial shape", (height, width), "equal height and width"
            ))
        expected_channels = self.w.shape[1]
        if channels != expected_channels:
            raise ValueError(format_value_error(
                "input channels", channels, str(expected_channels)
            ))
        p = self.padding

        # zero padding using slicing
        self.x_padded = np.zeros((batch, channels, height + 2 * p, width + 2 * p))
        self.x_padded[:, :, p:p + height, p:p + width] = X_in
        C_out = self.w.shape[0]
        K = self.w.shape[2]
        output_size = (height + 2 * p - K) // self.stride + 1
        if output_size < 1:
            raise ValueError(format_value_error(
                "output spatial size", output_size,
                "at least 1 so the filter fits inside the padded input",
            ))
        self.output_shape = (batch, C_out, output_size, output_size)
        windows = sliding_window_view(self.x_padded, (K, K), axis=(2, 3))
        windows = windows[:, :, ::self.stride, ::self.stride]
        self.col = windows.transpose(0, 2, 3, 1, 4, 5).reshape(
            batch * output_size * output_size, channels * K * K
        )
        output = self.col @ self.w.reshape(C_out, -1).T + self.b
        output = output.reshape(batch, output_size, output_size, C_out)
        output = output.transpose(0, 3, 1, 2)
        return output

    def backward(self, grad:np.ndarray)->np.ndarray:
        if grad.shape != self.output_shape:
            raise ValueError(format_value_error(
                "gradient shape", grad.shape, str(self.output_shape)
            ))
        batch, C_out, output_size, _ = self.output_shape
        channels = self.w.shape[1]
        K = self.w.shape[2]
        grad_col = grad.transpose(0, 2, 3, 1).reshape(-1, C_out)
        self.dw = (grad_col.T @ self.col).reshape(self.w.shape)
        self.db = grad_col.sum(axis=0)
        dx_col = (grad_col @ self.w.reshape(C_out, -1)).reshape(
            batch, output_size, output_size, channels, K, K
        ).transpose(0, 3, 1, 2, 4, 5)
        dx = np.zeros_like(self.x_padded)
        for row in range(K):
            for col in range(K):
                dx[:, :, row:row + output_size * self.stride:self.stride,
                   col:col + output_size * self.stride:self.stride] += dx_col[:, :, :, :, row, col]
        input_size = self.input_shape[2]
        p = self.padding
        return dx[:, :, p:p + input_size, p:p + input_size]

    def step(self, learning_rate:float, weight_decay:float = 0.0)->None:
        self.w -= learning_rate * (self.dw + weight_decay * self.w)
        self.b -= learning_rate * self.db


class Norm(Layer):

    def __init__(self, ord:int, axis:int | tuple[int, ...])->None:
        """Apply Lp normalization over the specified axes.

        Tips:
            For input shaped (B, C, H, W):
                axis=(2, 3): Normalize each channel independently over H and W.
                axis=1: Normalize the channel vector at each spatial position.
                axis=0: Warning!! This is not the Batch Norm.

        Args:
            ord: An integer specifying order of norm.
            axis: An integer or a tuple(len<=2) of integers specifying the normalization axes.
        """
        if isinstance(ord, bool) or not isinstance(ord,int):
            raise TypeError(format_type_error("ord", ord, "an int"))
        if ord < 1:
            raise ValueError(format_value_error("ord", ord, "a positive integer"))
        if not isinstance(axis,tuple):
            axis = (axis,)
        if len(axis) not in (1, 2):
            raise ValueError(format_value_error("axis", axis, "a tuple of length 1 or 2"))
        for i in axis:
            if isinstance(i, bool) or not isinstance(i,int):
                raise TypeError(format_type_error("axis entry", i, "an int"))
        self.axis = axis
        self.ord = ord

    def forward(self,X_in:np.ndarray)->np.ndarray:
        trailing_axes = tuple(range(-len(self.axis), 0))
        moved = np.moveaxis(X_in, self.axis, trailing_axes)
        outer_shape = moved.shape[:-len(self.axis)]
        vectors = moved.reshape(outer_shape + (-1,))
        norm = np.linalg.norm(vectors, ord=self.ord, axis=-1, keepdims=True)
        norm = norm.reshape(outer_shape + (1,) * len(self.axis))
        self.norm = np.moveaxis(norm, trailing_axes, self.axis)
        self.X_in = X_in.copy()
        X_out = X_in / self.norm
        self.X_out = X_out.copy()
        return X_out

    def backward(self,grad:np.ndarray)->np.ndarray:
        norm_grad = np.sign(self.X_in) * (np.abs(self.X_in) / self.norm) ** (self.ord - 1)
        projection = np.sum(grad * self.X_out, axis=self.axis, keepdims=True)
        return (grad - norm_grad * projection) / self.norm

class BatchNorm(Layer):

    def __init__(self, gamma:float=1, beta:float=0, train: bool | None=True)->None:
        """Standardize each neural activation with respect to its mean and variance over a bach of datapoints

        X_out = gamma * [X_in - mean(X_in)] / std(X_in) + beta

        Args:
            gamma: a float used to initialzie (1, C_in, 1, 1) shaped learnable paramter tensor
            beta: a float used to initialize (1, C_in, 1, 1) shaped learnable paramter tensor
            train: initial training mode; None uses the default training mode
    
        """

        if not isinstance(gamma, (int, float)):
            raise TypeError(format_type_error("gamma", gamma, "an int or float"))
        if not isinstance(beta, (int, float)):
            raise TypeError(format_type_error("beta", beta, "an int or float"))
        if train is not None and not isinstance(train, bool):
            raise TypeError(format_type_error("train", train, "a bool or None"))
        self.C_in = None
        self.gamma = gamma
        self.beta = beta
        self.training = True if train is None else train
        self.momentum = 0.1
        self.eps = 1e-5
        self.running_mean = None
        self.running_var = None

    def train(self, mode:bool | None=True)->BatchNorm:
        self.training = mode
        return self

    def forward(self, X_in:np.ndarray)->np.ndarray:
        if X_in.ndim != 4:
            raise ValueError(format_value_error(
                "input shape", X_in.shape, "(N, C, H, W)"
            ))

        if self.C_in is None:
            self.C_in = X_in.shape[1]
            self.gamma = np.full((1, self.C_in, 1, 1), self.gamma, dtype=float)
            self.beta = np.full((1, self.C_in, 1, 1), self.beta, dtype=float)
            self.running_mean = np.zeros((1, self.C_in, 1, 1))
            self.running_var = np.ones((1, self.C_in, 1, 1))
        if self.training:
            mean = np.mean(X_in, axis=(0,2,3), keepdims=True)
            var = np.var(X_in, axis=(0,2,3), keepdims=True)
            self.running_mean += self.momentum * (mean - self.running_mean)
            self.running_var += self.momentum * (var - self.running_var)
        else:
            mean = self.running_mean
            var = self.running_var
        if mean is None or var is None:
            raise RuntimeError("BatchNorm statistics are not initialized")
        self.std = np.sqrt(var + self.eps)
        self.X_norm = (X_in - mean) / self.std
        X_out = self.gamma * self.X_norm + self.beta
        return X_out

    def backward(self, grad:np.ndarray)->np.ndarray:
        self.dgamma = np.sum(grad * self.X_norm, axis=(0,2,3), keepdims=True)
        self.dbeta = np.sum(grad, axis=(0,2,3), keepdims=True)
        grad_norm = grad * self.gamma
        mean_grad = np.mean(grad_norm, axis=(0,2,3), keepdims=True)
        mean_projection = np.mean(grad_norm * self.X_norm, axis=(0,2,3), keepdims=True)
        return (grad_norm - mean_grad - self.X_norm * mean_projection) / self.std

    def step(self, learning_rate:float, weight_decay:float=0.0)->None:
        self.gamma -= learning_rate * (self.dgamma + weight_decay * self.gamma)
        self.beta  -= learning_rate * self.dbeta



class ReLu(Layer):
    """Create a rectified linear activation.

    Args:
        None.

    Returns:
        ReLu preserving input shape; negative values and the derivative at zero are zero.
    """
    def forward(self,X_in:np.ndarray)->np.ndarray:
        self.positive = X_in > 0
        return np.maximum(X_in,0)

    def backward(self,grad:np.ndarray)->np.ndarray:
        return np.where(self.positive,grad,0)


class LeakyReLu(Layer):
    """Create a leaky rectified linear activation.

    Return x for positive inputs and alpha*x otherwise. With alpha > 0,
    negative feature responses retain a gradient, reducing the risk of units
    becoming inactive throughout training. This provides nonlinear feature
    processing in a CNN while allowing negative responses to influence learning.

    Args:
        alpha: finite non-negative slope for inputs at or below zero, 0.01 by default

    Returns:
        LeakyReLu preserving input shape.
    """

    def __init__(self, alpha: float = 0.01)->None:
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.integer, np.floating)):
            raise TypeError(format_type_error("alpha", alpha, "a real number"))
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError(format_value_error(
                "alpha", alpha, "a finite non-negative number"
            ))
        self.alpha = alpha

    def forward(self, X_in:np.ndarray)->np.ndarray:
        self.input_shape = X_in.shape
        self.output_shape = X_in.shape
        self.positive = X_in > 0
        return np.where(self.positive, X_in, self.alpha * X_in)

    def backward(self, grad:np.ndarray)->np.ndarray:
        if grad.shape != self.output_shape:
            raise ValueError(format_value_error(
                "gradient shape", grad.shape, str(self.output_shape)
            ))
        # At zero, use the negative-side slope.
        return grad * np.where(self.positive, 1.0, self.alpha)


class GELu(Layer):
    """Create a Gaussian error linear activation using the tanh approximation.

    Approximate x*Phi(x), where Phi is the standard normal cumulative
    distribution function, to smoothly weight responses by their magnitude.
    This introduces nonlinearity with gradual suppression of negative inputs.
    In vision models, including vision transformers, it lets feature
    transformations learn complex relationships with a smooth activation.

    Args:
        None.

    Returns:
        GELu preserving input shape, with backward matching the tanh approximation.
    """

    def forward(self, X_in:np.ndarray)->np.ndarray:
        self.input_shape = X_in.shape
        self.output_shape = X_in.shape
        self.x = np.array(X_in, dtype=float, copy=True)
        self.tanh_term = np.tanh(
            np.sqrt(2.0 / np.pi) * (self.x + 0.044715 * self.x ** 3)
        )
        return 0.5 * self.x * (1.0 + self.tanh_term)

    def backward(self, grad:np.ndarray)->np.ndarray:
        if grad.shape != self.output_shape:
            raise ValueError(format_value_error(
                "gradient shape", grad.shape, str(self.output_shape)
            ))
        inner_derivative = np.sqrt(2.0 / np.pi) * (
            1.0 + 3.0 * 0.044715 * self.x ** 2
        )
        derivative = (
            0.5 * (1.0 + self.tanh_term)
            + 0.5 * self.x * (1.0 - self.tanh_term ** 2) * inner_derivative
        )
        return grad * derivative


class Tanh(Layer):
    """Create a hyperbolic tangent activation.

    Apply tanh(x) elementwise to produce bounded, zero-centered nonlinear
    responses. This can represent signed visual features or normalized image
    outputs when positive and negative values both matter. Its derivative
    1 - tanh(x)**2 becomes small for large input magnitudes.

    Args:
        None.

    Returns:
        Tanh preserving input shape and mapping values into (-1, 1).
    """

    def forward(self, X_in:np.ndarray)->np.ndarray:
        self.input_shape = X_in.shape
        self.output_shape = X_in.shape
        self.output = np.tanh(X_in)
        return self.output.copy()

    def backward(self, grad:np.ndarray)->np.ndarray:
        if grad.shape != self.output_shape:
            raise ValueError(format_value_error(
                "gradient shape", grad.shape, str(self.output_shape)
            ))
        return grad * (1.0 - self.output ** 2)


class MaxPool(Layer):
    """Create independent maximum pooling for each input channel.

    Keep the largest response in each local window. With stride greater
    than one, this compresses feature maps while retaining strong detections
    such as edges or texture patterns. Selecting a local maximum can make
    those detections less sensitive to small spatial displacements.

    Args:
        K: positive integer window size, 3 by default
        stride: positive integer step size; defaults to K

    Returns:
        MaxPool mapping (B, C, H, W) to (B, C, H_out, W_out).
        No padding is applied; incomplete edge windows are ignored.
    """

    def __init__(self,
                K: int = 3,
                *,
                stride: int | None = None)->None:
        """Initialize local pooling.

        Args:
            K: size of the square pooling window
            stride: window step size, K by default
        """
        if isinstance(K, bool) or not isinstance(K, int):
            raise TypeError(format_type_error("K", K, "an integer"))
        if K < 1:
            raise ValueError(format_value_error("K", K, "a positive integer"))
        if stride is None:
            stride = K
        if isinstance(stride, bool) or not isinstance(stride, int):
            raise TypeError(format_type_error("stride", stride, "an integer"))
        if stride < 1:
            raise ValueError(format_value_error("stride", stride, "a positive integer"))
        self.K = K
        self.stride = stride

    def forward(self, X_in:np.ndarray)->np.ndarray:
        self.input_shape = X_in.shape
        if X_in.ndim != 4:
            raise ValueError(format_value_error(
                "input shape", X_in.shape, "(B, C, H, W)"
            ))
        batch, channels, height, width = X_in.shape
        if channels < 1:
            raise ValueError(format_value_error(
                "input channels", channels, "at least 1"
            ))
        K = self.K
        if height < K or width < K:
            raise ValueError(format_value_error(
                "input spatial shape", (height, width),
                f"height and width each at least K={K}",
            ))
        output_height = (height - K) // self.stride + 1
        output_width = (width - K) // self.stride + 1
        self.output_shape = (batch, channels, output_height, output_width)
        output = np.zeros(self.output_shape)
        self.max_indices = np.zeros(self.output_shape, dtype=int)
        for n in range(batch):
            for c in range(channels):
                for row in range(output_height):
                    for col in range(output_width):
                        top = row * self.stride
                        left = col * self.stride
                        patch = X_in[n, c, top:top + K, left:left + K]
                        index = np.argmax(patch)
                        self.max_indices[n, c, row, col] = index
                        output[n, c, row, col] = patch.flat[index]
        return output

    def backward(self, grad:np.ndarray)->np.ndarray:
        if grad.shape != self.output_shape:
            raise ValueError(format_value_error(
                "gradient shape", grad.shape, str(self.output_shape)
            ))
        dx = np.zeros(self.input_shape)
        batch, channels, height, width = self.output_shape
        for n in range(batch):
            for c in range(channels):
                for row in range(height):
                    for col in range(width):
                        index = self.max_indices[n, c, row, col]
                        top = row * self.stride + index // self.K
                        left = col * self.stride + index % self.K
                        # Ties use the first maximum; overlapping windows add gradients.
                        dx[n, c, top, left] += grad[n, c, row, col]
        return dx


class MeanPool(Layer):
    """Create independent average pooling for each input channel.

    Replace each local window with its arithmetic mean to summarize feature
    strength over a region. With stride greater than one, this reduces
    spatial resolution and computation in a CNN. Averaging smooths local
    variations and retains contributions from every location in the window.

    Args:
        K: positive integer window size, 3 by default
        stride: positive integer step size; defaults to K

    Returns:
        MeanPool mapping (B, C, H, W) to (B, C, H_out, W_out).
        No padding is applied; incomplete edge windows are ignored.
    """

    def __init__(self, 
                K: int = 3,
                *,
                stride: int | None = None)->None:
        """Initialize local pooling.

        Args:
            K: size of the square pooling window
            stride: window step size, K by default
        """
        if isinstance(K, bool) or not isinstance(K, int):
            raise TypeError(format_type_error("K", K, "an integer"))
        if K < 1:
            raise ValueError(format_value_error("K", K, "a positive integer"))
        if stride is None:
            stride = K
        if isinstance(stride, bool) or not isinstance(stride, int):
            raise TypeError(format_type_error("stride", stride, "an integer"))
        if stride < 1:
            raise ValueError(format_value_error("stride", stride, "a positive integer"))
        self.K = K
        self.stride = stride

    def forward(self, X_in:np.ndarray)->np.ndarray:
        self.input_shape = X_in.shape
        if X_in.ndim != 4:
            raise ValueError(format_value_error(
                "input shape", X_in.shape, "(B, C, H, W)"
            ))
        batch, channels, height, width = X_in.shape
        if channels < 1:
            raise ValueError(format_value_error(
                "input channels", channels, "at least 1"
            ))
        K = self.K
        if height < K or width < K:
            raise ValueError(format_value_error(
                "input spatial shape", (height, width),
                f"height and width each at least K={K}",
            ))
        output_height = (height - K) // self.stride + 1
        output_width = (width - K) // self.stride + 1
        self.output_shape = (batch, channels, output_height, output_width)
        output = np.zeros(self.output_shape)
        for row in range(output_height):
            for col in range(output_width):
                top = row * self.stride
                left = col * self.stride
                patch = X_in[:, :, top:top + K, left:left + K]
                output[:, :, row, col] = patch.mean(axis=(2, 3))
        return output

    def backward(self, grad:np.ndarray)->np.ndarray:
        if grad.shape != self.output_shape:
            raise ValueError(format_value_error(
                "gradient shape", grad.shape, str(self.output_shape)
            ))
        dx = np.zeros(self.input_shape)
        K = self.K
        for row in range(self.output_shape[2]):
            for col in range(self.output_shape[3]):
                top = row * self.stride
                left = col * self.stride
                # Each input in the window receives an equal share of the gradient.
                dx[:, :, top:top + K, left:left + K] += (
                    grad[:, :, row, col, None, None] / (K * K)
                )
        return dx


class DownSample(Layer):
    """Apply Binomial low-pass filtering and Box average downsampling.

    Smooth each channel before reducing its sampling rate to attenuate high
    spatial frequencies that can cause aliasing. Then average non-overlapping
    s-by-s windows to form a coarser feature map. In CV, this supports
    multiscale representations and reduces the cost of later processing.

    Args:
        s: positive integer spatial reduction factor, 2 by default
        K: positive odd Binomial kernel size, 3 by default

    Returns:
        DownSample mapping (B, C, N, N) to (B, C, floor(N/s), floor(N/s)).
        Incomplete pooling windows are ignored. Low-pass weights are fixed.
    """

    def __init__(self, s: int = 2, *, K: int = 3)->None:
        if isinstance(s, bool) or not isinstance(s, int):
            raise TypeError(format_type_error("s", s, "an integer"))
        if s < 1:
            raise ValueError(format_value_error("s", s, "a positive integer"))
        if isinstance(K, bool) or not isinstance(K, int):
            raise TypeError(format_type_error("K", K, "an integer"))
        if K < 1 or K % 2 == 0:
            raise ValueError(format_value_error("K", K, "a positive odd integer"))
        self.s = s
        kernel = np.asarray(Binomial(K))
        self.low_pass = Conv(
            C_in=1, C_out=1,
            filter_bank=kernel[np.newaxis, np.newaxis, :, :],
        )
        self.pool = MeanPool(K=s, stride=s)

    def forward(self, X_in:np.ndarray)->np.ndarray:
        if X_in.ndim != 4:
            raise ValueError(format_value_error("input shape", X_in.shape, "(B, C, N, N)"))
        batch, channels, height, width = X_in.shape
        if channels < 1 or height != width or height < self.s:
            raise ValueError(format_value_error(
                "input shape", X_in.shape,
                f"(B, C, N, N) with C > 0 and N >= {self.s}",
            ))
        self.input_shape = X_in.shape
        # Fold channels into the batch to apply the same kernel independently.
        smoothed = self.low_pass(X_in.reshape(batch * channels, 1, height, width))
        pooled = self.pool(smoothed)
        output = pooled.reshape(batch, channels, *pooled.shape[-2:])
        self.output_shape = output.shape
        return output

    def backward(self, grad:np.ndarray)->np.ndarray:
        if grad.shape != self.output_shape:
            raise ValueError(format_value_error(
                "gradient shape", grad.shape, str(self.output_shape)
            ))
        batch, channels, _, _ = self.input_shape
        pooled_grad = grad.reshape(batch * channels, 1, *grad.shape[-2:])
        return self.low_pass.backward(
            self.pool.backward(pooled_grad)
        ).reshape(self.input_shape)


class UpSample(Layer):
    """Increase spatial resolution using nearest-neighbor replication.

    Copy each input value into an s-by-s output block to place a coarse
    feature map on a finer grid. In segmentation decoders and multiscale
    networks, this aligns spatial resolutions for subsequent processing or
    feature fusion. Replication increases the grid size without recovering
    image detail lost during downsampling.

    Args:
        s: positive integer spatial enlargement factor, 2 by default

    Returns:
        UpSample mapping (B, C, H, W) to (B, C, H*s, W*s).
        No trainable parameters are created.
    """

    def __init__(self, s: int = 2)->None:
        if isinstance(s, bool) or not isinstance(s, int):
            raise TypeError(format_type_error("s", s, "an integer"))
        if s < 1:
            raise ValueError(format_value_error("s", s, "a positive integer"))
        self.s = s

    def forward(self, X_in:np.ndarray)->np.ndarray:
        if X_in.ndim != 4 or any(size < 1 for size in X_in.shape[1:]):
            raise ValueError(format_value_error(
                "input shape", X_in.shape, "(B, C, H, W) with positive C, H, W"
            ))
        self.input_shape = X_in.shape
        output = np.repeat(np.repeat(X_in, self.s, axis=2), self.s, axis=3)
        self.output_shape = output.shape
        return output

    def backward(self, grad:np.ndarray)->np.ndarray:
        if grad.shape != self.output_shape:
            raise ValueError(format_value_error(
                "gradient shape", grad.shape, str(self.output_shape)
            ))
        batch, channels, height, width = self.input_shape
        return grad.reshape(
            batch, channels, height, self.s, width, self.s
        ).sum(axis=(3, 5))


class GlobalAveragePool(Layer):
    """Create spatial average pooling for each input channel.

    Average over the entire spatial grid to turn each feature map into one
    number describing its overall response. In image classification, this
    produces a compact descriptor for a classifier without learning separate
    weights for every spatial position, reducing dependence on feature location.

    Args:
        None.

    Returns:
        GlobalAveragePool mapping (B, C, H, W) to (B, C).
    """
    def forward(self, X_in:np.ndarray)->np.ndarray:
        self.input_shape = X_in.shape
        if X_in.ndim < 4 or X_in.shape[2] < 1 or X_in.shape[3] < 1:
            raise ValueError(format_value_error(
                "input shape", X_in.shape,
                "at least four dimensions with non-empty spatial axes 2 and 3",
            ))
        output = X_in.mean(axis=(2, 3))
        self.output_shape = output.shape
        return output

    def backward(self, grad:np.ndarray)->np.ndarray:
        height, width = self.input_shape[-2:]
        dx = np.zeros(self.input_shape)
        for n in range(self.input_shape[0]):
            for c in range(self.input_shape[1]):
                dx[n, c, :, :] = grad[n, c] / (height * width)
        return dx


class FC(Layer):
    """Create a fully connected layer computing input @ w + b.

    Learn an affine mapping in which every output combines all input
    features. In image classification, this often maps a pooled visual
    descriptor to one score per class, learning which feature combinations
    support each class. Hidden FC layers can be paired with activations to
    learn nonlinear combinations of features.

    Args:
        C_in: number of input features
        C_out: number of output features
        seed: optional random initialization seed
        b: optional bias with shape (C_out,); defaults to zeros

    Returns:
        FC mapping inputs (B, C_in) to outputs (B, C_out).
    """

    def __init__(
        self,
        C_in:int,
        C_out:int,
        *,
        seed:int | None = None,
        b:np.ndarray | None = None,
    )->None:
        rng = np.random.default_rng(seed)

        # initialize w
        self.w = rng.normal(0.0, np.sqrt(1.0 / C_in),
                                 (C_in, C_out))

        # initialize b
        if b is None:
            self.b = np.zeros(C_out)
        else:
            if b.shape != (C_out,):
                raise ValueError(format_value_error("b shape", b.shape, str((C_out,))))
            self.b = np.array(b, dtype=float, copy=True)
        

    def forward(self, X_in:np.ndarray)->np.ndarray:
        self.input_shape = X_in.shape
        self.x = X_in
        output = X_in @ self.w + self.b
        self.output_shape = output.shape
        return output

    def backward(self, grad:np.ndarray)->np.ndarray:
        self.dw = self.x.T @ grad
        self.db = grad.sum(axis=0)
        return grad @ self.w.T

    def step(self, learning_rate:float, weight_decay:float = 0.0)->None:
        self.w -= learning_rate * (self.dw + weight_decay * self.w)
        self.b -= learning_rate * self.db
