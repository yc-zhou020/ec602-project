# CNNTutorial Specification

## Mathematical Notation

1. Data: $X_{in} \in \mathbb{R}^{B \times C_{in} \times M \times M}$
2. Weight: $w \in \mathbb{R}^{C_{out} \times C_{in} \times K \times K}$
3. Bias: $b \in \mathbb{R}^{C_{out}}$
4. $B$: batch size
5. $C_{in}$: number of input channels
6. $C_{out}$: number of output channels
7. $M$: input size; $K$: kernel size; $P$: padding; $S$: stride.

#### Batch and Channel

1. $B_{out}=B_{in}=B$
2. $C_{out}$: number of filters; $w$ and $b$ are shared across the batch.

#### Shape

1. $N=[\frac{M+2P-K}{S}]_{floor}+1$
2. $B,C_{in},C_{out},M,K,S \in \mathbb{Z}_{>0}$, $P \in \mathbb{Z}_{\geq 0}$, $M+2P \geq K$.

#### Output

1. Output: $X_{out} \in \mathbb{R}^{B \times C_{out} \times N \times N}$
2. Single sample: $X_{in}^{(i)} \in \mathbb{R}^{C_{in} \times M \times M}$, $X_{out}^{(i)} \in \mathbb{R}^{C_{out} \times N \times N}$, $i=1,\ldots,B$.


## Module: CNNTutorial.layers

### CNNTutorial.layers.Layer

#### Type

Callable base class.

Inheritance: `Layer()`.

#### Argument

Arguments are described in the subclass entries.

#### Output

Outputs are described in the subclass entries.

#### Edge Cases

Edge cases are described in the subclass entries.

#### Standard Error

`forward` and `backward` raise `NotImplementedError`; `step` is a no-op.


#### test_each_layer_numerical_gradient


### CNNTutorial.layers.Network

#### Info

To construct a CNN network using selected layers. It can also be used to define a nested layer.

#### Type

Callable class.

Inheritance: `Network(Layer)`.

#### Argument

- `*layers`: layers evaluated in the supplied order

#### Output

`Network` applying layers `forward` and gradients in reverse order.

#### Edge Cases

An empty network forwards its input unchanged. `len` and indexing address direct children; nested networks count as one child. `expand_layers` recursively yields non-`Network` leaves in execution order. Selected layers are original objects, not copies. Slices return tuples.

#### Standard Error

Explicitly raises `ValueError`. Explicit checks cover `weight_decay`; unchecked inputs may produce native Python or NumPy errors.


#### test_network_shared_layer_gradient

#### test_network_expand_layers_execution_order


### CNNTutorial.layers.Conv

#### Info

Build a convolution layer using a filter bank (inital weight).

#### Type

Callable class.

Inheritance: `Conv(Layer)`.

#### Argument

- `C_in`: number of input channels
- `C_out`: number of output channels, 1 by default
- `filter_bank`: required weights with shape `(C_out, C_in, K, K)`
- `stride`: kernel `step` size, 1 by default
- `padding`: zero-`padding` width; defaults to `K // 2`
- `initial_bias`: optional bias with shape `(C_out,)`; defaults to zeros

#### Output

`Conv` mapping square inputs `(B, C_in, H, H)` to `(B, C_out, N, N)`,
where `N = (H + 2 * padding - K) // stride + 1`.

#### Edge Cases

Uses cross-correlation without flipping kernels. Default `padding` is `K // 2`, including for even `K`. Initial weights and biases are copied. Input spatial dimensions must be square; the kernel must fit the padded input. `backward` requires cached `forward` state.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `stride`, `padding`, `filter_bank shape`, `input shape`, `input spatial shape`, `input channels`, `output spatial size`, `gradient shape`, `initial_bias shape`; unchecked inputs may produce native Python or NumPy errors.


#### test_conv_C_out_smaller_than_number_of_filters

#### test_conv_C_out_larger_than_number_of_filters

#### test_conv_C_out_matches_number_of_filters

#### test_conv_C_in_mismatch_filter_bank_channels

#### test_conv_C_in_matches_filter_bank_channels


### CNNTutorial.layers.ReLu

#### Info

Introduce nonliearity to network using ReLU.

#### Type

Callable class.

Inheritance: `ReLu(Layer)`.

#### Argument

`None`.

#### Output

`ReLu` preserving input shape; negative values and the derivative at zero are zero.

#### Edge Cases

Zero and negative inputs have zero derivative. Input shape is preserved.

#### Standard Error

No explicit argument-validation exception is raised by this API; unsupported inputs may produce native Python or NumPy errors.


### CNNTutorial.layers.LeakyReLu

#### Info

Introduce nonlinearity while retaining gradients for negative feature responses.

#### Type

Callable class.

Inheritance: `LeakyReLu(Layer)`.

#### Argument

- `alpha`: finite non-negative slope for inputs at or below zero, 0.01 by default

#### Output

`LeakyReLu` preserving input shape.

#### Edge Cases

Inputs at or below zero use slope `alpha` in both `forward` and `backward`. `backward` requires cached `forward` state.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `alpha`, `gradient shape`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.layers.GELu

#### Info

Smoothly gate feature responses with an approximate Gaussian activation.

#### Type

Callable class.

Inheritance: `GELu(Layer)`.

#### Argument

`None`.

#### Output

`GELu` preserving input shape, with `backward` matching the tanh approximation.

#### Edge Cases

Uses the tanh approximation rather than the exact Gaussian CDF. `backward` requires cached `forward` state.

#### Standard Error

Explicitly raises `ValueError`. Explicit checks cover `gradient shape`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.layers.Tanh

#### Info

Map visual feature responses to a bounded, signed range.

#### Type

Callable class.

Inheritance: `Tanh(Layer)`.

#### Argument

`None`.

#### Output

`Tanh` preserving input shape and mapping values into `(-1, 1)`.

#### Edge Cases

Large magnitudes may numerically saturate at -1 or 1. `backward` requires cached output.

#### Standard Error

Explicitly raises `ValueError`. Explicit checks cover `gradient shape`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.layers.MaxPool

#### Info

Reduce spatial resolution while retaining the strongest local feature responses.

#### Type

Callable class.

Inheritance: `MaxPool(Layer)`.

#### Argument

- `K`: positive integer window size, 3 by default
- `stride`: positive integer `step` size; defaults to `K`

#### Output

`MaxPool` mapping `(B, C, H, W)` to `(B, C, H_out, W_out)`.
No `padding` is applied; incomplete edge windows are ignored.

#### Edge Cases

No `padding` is applied; incomplete trailing windows are ignored. Tied maxima use the first flattened maximum. Overlapping windows accumulate gradients.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `K`, `stride`, `input shape`, `input channels`, `input spatial shape`, `gradient shape`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.layers.MeanPool

#### Info

Summarize local feature responses by spatial averaging.

#### Type

Callable class.

Inheritance: `MeanPool(Layer)`.

#### Argument

- `K`: positive integer window size, 3 by default
- `stride`: positive integer `step` size; defaults to `K`

#### Output

`MeanPool` mapping `(B, C, H, W)` to `(B, C, H_out, W_out)`.
No `padding` is applied; incomplete edge windows are ignored.

#### Edge Cases

No `padding` is applied; incomplete trailing windows are ignored. Each window distributes its gradient uniformly; overlapping contributions accumulate.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `K`, `stride`, `input shape`, `input channels`, `input spatial shape`, `gradient shape`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.layers.DownSample

#### Info

Reduce spatial resolution after low-pass filtering to limit aliasing.

#### Type

Callable class.

Inheritance: `DownSample(Layer)`.

#### Argument

- `s`: positive integer spatial reduction factor, 2 by default
- `K`: positive odd `Binomial` kernel size, 3 by default

#### Output

`DownSample` mapping `(B, C, N, N)` to `(B, C, floor(N/s), floor(N/s))`.
Incomplete pooling windows are ignored. Low-pass weights are fixed.

#### Edge Cases

Fixed `Binomial` low-pass filtering precedes spatial reduction. `K` must be odd. Incomplete pooling windows are ignored; weights are not trainable.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `s`, `K`, `input shape`, `gradient shape`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.layers.UpSample

#### Info

Enlarge feature maps by nearest-neighbor repetition.

#### Type

Callable class.

Inheritance: `UpSample(Layer)`.

#### Argument

- `s`: positive integer spatial enlargement factor, 2 by default

#### Output

`UpSample` mapping `(B, C, H, W)` to `(B, C, H*s, W*s)`.
No trainable parameters are created.

#### Edge Cases

Nearest-neighbor repetition supports rectangular spatial grids. `s=1` preserves values. `backward` sums gradients over each repeated block.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `s`, `input shape`, `gradient shape`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.layers.GlobalAveragePool

#### Info

Convert spatial feature maps into per-channel descriptors for classification.

#### Type

Callable class.

Inheritance: `GlobalAveragePool(Layer)`.

#### Argument

`None`.

#### Output

`GlobalAveragePool` mapping `(B, C, H, W)` to `(B, C)`.

#### Edge Cases

Averages axes 2 and 3. The `forward` check permits more than four dimensions, but the documented `forward`/`backward` contract is four-dimensional image batches.

#### Standard Error

Explicitly raises `ValueError`. Explicit checks cover `input shape`; unchecked inputs may produce native Python or NumPy errors.


#### test_global_average_pool_five_dimensional_gradient


### CNNTutorial.layers.SoftMax

#### Info

Convert class costs into probabilities for classification and backpropagation.

#### Type

Callable class.

Inheritance: `SoftMax(Layer)`.

#### Argument

`None`.

#### Output

`SoftMax` mapping scores `(B, C)`, `C > 0`, to `probabilities` of the same shape.

#### Edge Cases

Uses negative scores: lower scores receive greater probability. Stores stable `log_probabilities`. Very small `probabilities` may underflow to zero.

#### Standard Error

Explicitly raises `ValueError`. Explicit checks cover `input shape`, `gradient shape`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.layers.FC

#### Info

Map visual descriptors to learned output features or class scores.

#### Type

Callable class.

Inheritance: `FC(Layer)`.

#### Argument

- `C_in`: number of input features
- `C_out`: number of output features
- `seed`: optional random initialization seed
- b: optional bias with shape `(C_out,)`; defaults to zeros

#### Output

`FC` mapping inputs `(B, C_in)` to outputs `(B, C_out)`.

#### Edge Cases

Input must match the configured feature dimension. `backward` and `step` use cached `forward` values and gradients.

#### Standard Error

Explicitly raises `ValueError`. Explicit checks cover `b shape`; unchecked inputs may produce native Python or NumPy errors.


#### test_fc_C_in_mismatch_previous_output_features

#### test_fc_C_in_matches_previous_output_features


## Module: CNNTutorial.loss_function

### CNNTutorial.loss_function.LossFunction

#### Info

Define a common callable interface for batch-mean losses, matching the stateful style of `Layer`.

#### Type

Callable base class.

#### Argument

`None` at construction. Subclasses implement `forward(predictions, labels)` and `backward()`.

#### Output

`loss(predictions, labels)` delegates to `forward` and returns a scalar float.
`backward()` returns the gradient with respect to the most recent forward
predictions, with matching shape and batch-mean scaling already included.

#### Edge Cases

Instances cache only their most recent successful forward state. Call `backward()` before another forward overwrites it. Built-in subclasses copy the cached data needed for gradients so later caller mutations do not change that state.

#### Standard Error

Base `forward` and `backward` raise `NotImplementedError`. Built-in subclasses raise `RuntimeError` if `backward` is called before a successful forward.


### CNNTutorial.loss_function.CrossEntropyLoss

#### Info

Penalize low predicted probability for the correct image class.

#### Type

Callable class. Inheritance: `CrossEntropyLoss(LossFunction)`.

#### Argument

Constructor: `CrossEntropyLoss()`.

`forward(probabilities, labels)` / `loss(probabilities, labels)`:

- `probabilities`: finite real matrix `(B, C)`, with positive `B`, `C`, values
  in `[0, 1]` and rows summing to one (`rtol=1e-6`, `atol=1e-8`).
- `labels`: integer class indices `(B,)`, each in `[0, C)`.

#### Output

Mean negative log probability of the labeled classes as a float.
`backward()` returns the gradient with respect to the cached probabilities:
`-1/(B*p)` at the labeled classes and zero elsewhere. It excludes the
derivative of a preceding `SoftMax`.

#### Edge Cases

Selected probabilities are floored at `np.finfo(float).tiny` for both the logarithm and gradient denominator. All losses use the same training path through `SoftMax.backward`; there is no fused score-gradient path. If SoftMax probabilities underflow to zero, flooring keeps the loss and probability gradient finite but cannot recover the original score gradient. No `log_probabilities` argument is accepted.

#### Standard Error

`TypeError`: Inputs are not real numeric arrays or labels are not integers.
`ValueError`: Shapes, values, label indices, or probability distributions are invalid.
`RuntimeError`: `backward()` is called before a successful forward.


### CNNTutorial.loss_function.HingeLoss

#### Info

Encourage a score margin between the correct image class and its strongest competitor.

#### Type

Callable class. Inheritance: `HingeLoss(LossFunction)`.

#### Argument

Constructor: `HingeLoss(margin=1.0)`.

- `margin`: finite non-negative required score gap, 1.0 by default.

`forward(scores, labels)` / `loss(scores, labels)`:

- `scores`: finite real scores of shape `(B, C)`, with `B > 0` and `C >= 2`.
  Higher scores indicate a preferred class. Negate cost-style scores
  if lower values indicate a preferred class. No softmax is applied.
- `labels`: integer class indices of shape `(B,)`, each in `[0, C)`.

#### Output

Mean loss as a float. `backward()` returns the mean-loss subgradient with
respect to the cached scores, using the instance's configured margin.

#### Edge Cases

Higher scores are preferred, unlike `SoftMax` cost scores. Direct calls can use raw scores; `Train` passes the model's output probabilities. At zero hinge loss the `backward` subgradient is zero; tied competing classes use the first maximum. Requires at least two classes.

#### Standard Error

`TypeError`: Inputs have non-real dtypes, `labels` are not integers, or
    `margin` is not a real scalar.
`ValueError`: Shapes, values, label indices, or `margin` are invalid.
`RuntimeError`: `backward()` is called before a successful forward.


### CNNTutorial.loss_function.BrierLoss

#### Info

Measure squared error between predicted and target class probabilities.

#### Type

Callable class. Inheritance: `BrierLoss(LossFunction)`.

#### Argument

Constructor: `BrierLoss()`.

`forward(probabilities, labels)` / `loss(probabilities, labels)`:

- `probabilities`: finite real `probabilities` of shape `(B, C)`, with `B`, `C`
  positive, values in `[0, 1]`, and rows summing to one (`rtol=1e-6`,
  `atol=1e-8`). No softmax or sigmoid is applied. For binary positive
  `probabilities` `p`, supply both classes as `(1-p, p)`.
- `labels`: integer class indices of shape `(B,)` in `[0, C)`, or target
  distributions of shape `(B, C)` obeying the same probability checks.

#### Output

Mean loss as a float, summing over classes rather than averaging them.
`backward()` returns `2*(p-q)/B` from the cached forward inputs.

#### Edge Cases

Accepts class indices or soft `targets`. Sums over classes, then averages samples. Binary `probabilities` must include both classes. Probability row sums use `rtol=1e-6` and `atol=1e-8`.

#### Standard Error

`TypeError`: Inputs have non-real dtypes or class indices are not integers.
`ValueError`: Arrays are empty, shapes do not match, values are non-finite,
    indices are out of range, or probability distributions are invalid.
`RuntimeError`: `backward()` is called before a successful forward.


### CNNTutorial.loss_function.KLDivergence

#### Info

Measure disagreement between target and predicted class distributions for soft-target learning.

#### Type

Callable class. Inheritance: `KLDivergence(LossFunction)`.

#### Argument

Constructor: `KLDivergence()`.

`forward(probabilities, targets)` / `loss(probabilities, targets)`:

- `probabilities`: predicted finite real `probabilities` `p` of shape `(B, C)`,
  with positive `B`, `C`, values in `[0, 1]`, and rows summing to one
  (`rtol=1e-6`, `atol=1e-8`). No softmax or sigmoid is applied. Binary
  predictions must include both class `probabilities` `(1-p, p)`.
- `targets`: target distributions `q` with the same shape and probability
  checks, or integer class indices of shape `(B,)` in `[0, C)`.

#### Output

Mean divergence as a float, using natural logarithms. Zero target
entries contribute zero, including when `p` is also zero. If `q > 0`
where `p = 0`, return positive infinity without clipping `probabilities`.
`backward()` returns `-q/(B*p)` from the cached inputs where `q > 0` and
zero elsewhere; it requires `p > 0` wherever `q > 0`.

#### Edge Cases

Computes `D_KL(target || prediction)` with natural logarithms. Zero target entries contribute zero. Returns positive infinity when a positive target has a zero prediction; `backward` rejects that case. Probability row sums use `rtol=1e-6` and `atol=1e-8`.

#### Standard Error

`TypeError`: Inputs have non-real dtypes or class indices are not integers.
`ValueError`: Arrays are empty, shapes do not match, values are non-finite,
    indices are out of range, or distributions are invalid. `backward`
    also raises if `q > 0` where `p = 0`, since the gradient is not finite.
`RuntimeError`: `backward()` is called before a successful forward.


## Module: CNNTutorial.kernel_function

### CNNTutorial.kernel_function.steering_equation

#### Info

Steer a filter using basis filters.

#### Type

Function.

#### Argument

- `g_x`: non-empty square two-dimensional basis kernel
- `g_y`: optional basis kernel of the same shape; when omitted, generated
  by rotating `g_x` counterclockwise by `pi/2` using `np.rot90`
- `theta`: finite real direction angle in radians, 0 by default

#### Output

NumPy array `cos(theta) * g_x + sin(theta) * g_y`, with the input shape.
Bases must be linearly independent and fit first-order angular
structure on each radius: `g_x = a*x + b*y`, `g_y = a*y - b*x`.
Coordinates use `x` rightward and `y` upward; positive angles are
counterclockwise. Checks use `rtol=1e-5` and `atol=1e-8`.
Passing validates sampled angular structure, not arbitrary-angle
agreement with an array interpolation method.

#### Edge Cases

Omitted `g_y` is `np.rot90(g_x)`. Bases must be finite, linearly independent, and satisfy first-order angular structure on each radius; center coefficients must be zero. Uses `x` rightward, `y` upward and counterclockwise positive angles; fit tolerances are `rtol=1e-5` and `atol=1e-8`. This does not validate arbitrary-angle interpolation agreement.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `theta`, `g_x shape`, `g_y shape`, `basis kernels`, `basis rank`, `g_x angular coefficients`, `g_y angular coefficients`, `basis center coefficients`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.kernel_function.normalized_format

#### Info

Find a kernel’s gain (a number) and coefficient (a normalized matrix).

#### Type

Function.

#### Argument

- `kernel`: array-like `Kernel` object with a `gain` attribute

#### Output

Tuple `(gain, coefficient)`, where coefficient is an integer array.
Rounding is suitable only when `kernel * gain` represents integers.

#### Edge Cases

Requires a `gain` attribute. Rounding only recovers meaningful integer coefficients when `kernel * gain` represents integers; there is no explicit validation.

#### Standard Error

No explicit argument-validation exception is raised by this API; unsupported inputs may produce native Python or NumPy errors.


## Module: CNNTutorial.filter_bank

### CNNTutorial.filter_bank.Kernel

#### Type

Base class.

Inheritance: `Kernel(np.ndarray)`.

#### Argument

Arguments are described in the subclass entries.

#### Output

Outputs are described in the subclass entries.

#### Edge Cases

Edge cases are described in the subclass entries.

#### Standard Error

Explicitly raises `ValueError` if `values` is not two-dimensional, is empty,
or is not square. Explicit checks cover `kernel dimensions` and `kernel shape`;
unchecked inputs may produce native Python or NumPy errors.


#### test_one_dimensional_kernel

#### test_three_dimensional_kernel

#### test_non_square_kernel

#### test_empty_kernel

#### test_kernel_size_disagree_K

#### test_square_kernel


### CNNTutorial.filter_bank.Filter

#### Info

Build a filter (tensor) using kernels (2D matrix).

#### Type

Class.

Inheritance: `Filter(np.ndarray)`.

#### Argument

not callable

#### Output

`Filter` with shape `(C_in, K, K)`.

#### Edge Cases

Requires a non-empty list, positive integer `C_in` matching its length, and identical square 2-D kernel shapes. The implementation does not explicitly reject zero-width square kernels.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `kernels`, `kernels count`, `C_in`, `kernel shapes`; unchecked inputs may produce native Python or NumPy errors.


#### test_different_kernel_size

#### test_filter_C_in_mismatch_number_of_kernels

#### test_filter_empty_kernel_list

#### test_filter_empty_kernel


### CNNTutorial.filter_bank.FilterBank

#### Info

Build initial weight of a Conv layer using a group of filters.

#### Type

Class.

Inheritance: `FilterBank(np.ndarray)`.

#### Argument

not callable

#### Output

`FilterBank` with shape `(C_out, C_in, K, K)`.

#### Edge Cases

Requires a non-empty list, positive integer `C_out` matching its length, and identical non-empty `(C_in, K, K)` filter shapes.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `filters`, `filters count`, `C_out`, `filter shapes`; unchecked inputs may produce native Python or NumPy errors.


#### test_filter_bank_C_out_mismatch_number_of_filter

#### test_filter_bank_different_input_channels

#### test_filter_bank_different_kernel_size

#### test_filter_bank_empty_input_channels

#### test_filter_bank_empty_filter_list


### CNNTutorial.filter_bank.Binomial

#### Info

A discretized version of Gaussian filter.

#### Type

Class.

Inheritance: `Binomial(Kernel)`.

#### Argument

not callable

#### Output

`Binomial` kernel with shape `(K, K)` and coefficients summing to one.

#### Edge Cases

`K=1` produces a unit kernel. Even positive `K` is allowed. Boolean sizes are rejected.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `K`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.filter_bank.Box

#### Info

Smooth images or feature maps by uniform local averaging.

#### Type

Class.

Inheritance: `Box(Kernel)`.

#### Argument

not callable

#### Output

`Box` kernel with shape `(K, K)` and equal coefficients summing to one.

#### Edge Cases

`K=1` produces a unit kernel. Even positive `K` is allowed. Boolean sizes are rejected.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `K`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.filter_bank.RandKernel

#### Info

A normalized matrix having random number as elements.

#### Type

Class.

Inheritance: `RandKernel(Kernel)`.

#### Argument

not callable

#### Output

`RandKernel` with shape `(K, K)` and coefficients summing to one.

#### Edge Cases

Uses a local NumPy `default_rng(seed)`. Reusing a seed reproduces coefficients. Boolean sizes are rejected.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `K`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.filter_bank.Gabor

#### Info

Detect oriented textures and spatial frequency patterns.

#### Type

Class.

Inheritance: `Gabor(Kernel)`.

#### Argument

not callable

#### Output

`Gabor` kernel with shape `(K, K)` and approximately zero coefficient sum.

#### Edge Cases

`K` must be positive and odd; `K=1` produces zero after mean subtraction. `sigma`, `wavelength` and `gamma` must be positive real scalars. The implementation does not explicitly reject non-finite real parameters.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `K`, `sigma`, `wavelength`, `gamma`, `theta`, `phase`; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.filter_bank.SobelFeldman

#### Info

Estimate directional image gradients for edge analysis.

#### Type

Class.

Inheritance: `SobelFeldman(Kernel)`.

#### Argument

not callable

#### Output

`SobelFeldman` kernel with shape `(K, K)`.

#### Edge Cases

Both odd and even `K >= 2` are supported. direction is exactly `x` or `y`. Kernels are unnormalized; direction metadata is stored.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `K`, direction; unchecked inputs may produce native Python or NumPy errors.


### CNNTutorial.filter_bank.Laplacian

#### Info

Highlight second-order spatial intensity changes for edge analysis.

#### Type

Class.

Inheritance: `Laplacian(Kernel)`.

#### Argument

not callable

#### Output

`Laplacian` kernel with shape `(K, K)` and `accuracy` order `K - 1`.

#### Edge Cases

Only odd `K >= 3` is supported. Accuracy order is `K-1`; coefficients are not normalized as smoothing weights.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `K`; unchecked inputs may produce native Python or NumPy errors.


## Module: CNNTutorial.training

### CNNTutorial.training.Train

#### Info

Optimize image-classification parameters and track per-epoch training and optional test metrics.

#### Type

Function.

#### Argument

- `model`: classification model with `expand_layers` and `step` methods; its
  final layer must be `SoftMax` and its output must be class `probabilities`
- `images`: training image array with a non-empty sample dimension matching
  `labels`; must support indexing by an array of sample indices
- `labels`: one-dimensional integer array of training class indices in
  `[0, num_classes)`
- `num_epochs`: number of training epochs, 5 by default; must be positive
- `learning_rate`: positive gradient descent step size, 0.5 by default
- `weight_decay`: non-negative L2 weight decay coefficient, 0.001 by default
- `loss_function`: `LossFunction` instance, `None` by default to create a fresh
  `CrossEntropyLoss`. Calling it with `(probabilities, labels)` computes mean
  loss and caches forward state. `backward()` returns the mean loss gradient
  with respect to the cached probabilities, with the same shape. Used for
  both training and test loss. Custom losses subclass `LossFunction` and
  implement `forward(predictions, labels)` and `backward()`.
- `batch_size`: positive integer number of samples per batch; when `None`,
  the whole training dataset is used, `None` by default
- `shuffle`: whether to shuffle training samples each epoch, `True` by default
- `seed`: seed for the random generator used to shuffle training samples,
  `None` by default
- `freeze`: layer or iterable of layers to freeze for this call, e.g.
  `[model[0][1], model[2]]`; nested networks are frozen recursively.
  Gradients still propagate, but weights and biases are not updated
  or decayed. `None` freezes no layers.
- `test_images`: optional test image array with a non-empty sample dimension
  matching `test_labels`; must be provided together with `test_labels`
- `test_labels`: optional one-dimensional integer array of test class indices
  in `[0, num_classes)`; must be provided together with `test_images`

#### Output

Dictionary containing per-epoch lists under `loss` and `accuracy`, with
`test_loss` and `test_accuracy` included when test data is provided.
Training metrics use predictions before each batch update and are
weighted by sample count. Test metrics are measured after each epoch
without parameter updates. Loss excludes the L2 penalty, and all
accuracies are fractions in `[0, 1]`. The model is trained in place.

#### Edge Cases

Mutates model parameters and prints epoch progress. `batch_size=None` uses the entire training set. Training metrics use predictions before each batch update; test metrics use the model after the epoch. Loss excludes weight decay. freeze uses object identity and recursively expands nested networks; objects outside the model have no effect; frozen layers still transmit gradients. Every loss follows the same forward/backward path, including `SoftMax.backward()`. Loss state is overwritten by evaluation forwards; each training batch performs a fresh forward before backward.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `loss_function`, `images/labels lengths`, `labels shape/dtype`, `num_epochs`, `learning_rate`, `weight_decay`, `test_images/test_labels`, `batch_size`, `model final layer`, `test_images/test_labels lengths`, `test_labels shape/dtype`, `label index`, `loss gradient shape`, `test label index`; unchecked inputs may produce native Python or NumPy errors.


#### test_model_accuracy


## Module: CNNTutorial.error_message_template

### CNNTutorial.error_message_template.format_value_error

#### Info

Standardize validation messages for invalid values in the vision pipeline.

#### Type

Function.

#### Argument

- `name`: Name of the invalid argument.
- `value`: Invalid value received from the caller.
- `expected`: Human-readable description of the accepted value.
- `reason`: Optional explanation of why the value is invalid.

#### Output

A consistently formatted message suitable for `ValueError`.

#### Edge Cases

Returns text without raising an exception. Appends Reason only when `reason is not None`; values use `repr` formatting.

#### Standard Error

No explicit argument-validation exception is raised by this API; unsupported inputs may produce native Python or NumPy errors.


### CNNTutorial.error_message_template.format_type_error

#### Info

Standardize validation messages for invalid argument types in the vision pipeline.

#### Type

Function.

#### Argument

- `name`: Name of the invalid argument.
- `value`: Invalid argument received from the caller.
- `expected`: Human-readable description of the accepted argument.
- `reason`: Optional explanation of why the argument is invalid.

#### Output

A consistently formatted message suitable for `TypeError`.

#### Edge Cases

Returns text without raising an exception. Appends Reason only when `reason is not None`; values use `repr` formatting.

#### Standard Error

No explicit argument-validation exception is raised by this API; unsupported inputs may produce native Python or NumPy errors.


## Module: CNNTutorial.observe

### CNNTutorial.observe.ShowFeatureMap

#### Info

Visualize selected spatial output channels at an explicitly specified network layer.

#### Type

Class.

Inheritance: `ShowFeatureMap()`.

#### Argument

not callable

#### Output

`ShowFeatureMap` constructed with `model`, `images`, required keyword-only `layer_index`,
and optional `c_out_indices=None`, `image_indices=None`, `plot_name=None`, `show=True`, `path=None`.
`feature_maps` stores the selected output channels with shape `(B, C_selected, H, W)`;
each `feature_maps[b, c]` is one two-dimensional feature map displayed as a heatmap.
`c_out_indices` records the original output channel indices in the supplied order,
and `image_indices` records the original image indices used only as plot labels.
Call after training: evaluation overwrites the model's `forward` caches.

#### Edge Cases

`layer_index` is required, addresses direct children only, and must be non-negative.
A nested `Network` is visualized after its complete `forward` pass.
`images` accepts `(H, W)`, `(C_in, H, W)`, or `(B, C_in, H, W)`;
a grayscale image gains batch and channel axes, and a three-dimensional input is
always interpreted as a single multichannel image and gains a batch axis.
The target output must be non-empty `(B, C_out, H, W)` with the same batch size as the input;
feature vectors such as `(B, C_out)` are rejected.
`c_out_indices` is a non-empty iterable of integers in `[0, C_out)`; `None` selects all
channels. Selection preserves order and repeated indices. Stored maps are independent
of the layer's output array.
`image_indices` must contain one non-negative integer label per supplied image;
`None` uses `0` through `B-1`. It does not select samples: slice `images` before calling.
`show=False` and `path=None` returns without plotting. Evaluation overwrites `forward` caches.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `show`, `plot_name`,
`path`, `layer_index`, model, `images shape`, `image_indices length`, `image_indices`,
`c_out_indices`, `feature map shape`, and `feature map batch size`.
Missing `layer_index` raises native Python `TypeError`; unchecked inputs may produce
native Python or NumPy errors.
