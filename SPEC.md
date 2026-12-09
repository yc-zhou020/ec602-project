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


### CNNTutorial.layers.BatchNorm

#### Info

Standardize each channel activation with respect to its batch mean and variance.

#### Type

Callable class.

Inheritance: `BatchNorm(Layer)`.

#### Argument

- `gamma`: scalar used to initialize the learnable `(1, C_in, 1, 1)` scale parameter, 1 by default
- `beta`: scalar used to initialize the learnable `(1, C_in, 1, 1)` shift parameter, 0 by default
- `train`: initial training mode, `True` by default; `None` selects the default training mode

#### Output

`BatchNorm` standardizing four-dimensional image batches `(N, C, H, W)` with
`X_out = gamma * (X_in - mean) / sqrt(var + eps) + beta`, preserving the input
shape. The mean and variance are computed per channel over axes `(0, 2, 3)`.

#### Edge Cases

The scalar `gamma` and `beta` are broadcast to `(1, C_in, 1, 1)` learnable
parameters on the first forward call, which also initializes the running mean
to zeros and the running variance to ones. In training mode the batch mean and
variance are used and the running statistics are updated with fixed momentum
`0.1`; in evaluation mode the running statistics are used. `eps` is fixed at
`1e-5`. `backward` requires cached forward state.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `gamma`,
`beta`, `train`, and `input shape`; unchecked inputs may produce native Python
or NumPy errors.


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

Define a common callable interface for scalar losses, matching the stateful style of `Layer`.

#### Type

Callable base class.

#### Argument

`None` at construction. Subclasses implement `forward(logits, labels)` and `backward()`.

#### Output

`loss(logits, labels)` delegates to `forward` and returns a scalar float.
`backward()` returns the gradient with respect to the first input of the most
recent forward call, with matching shape and the loss reduction already applied.

#### Edge Cases

Instances cache only their most recent successful forward state. Call `backward()` before another forward overwrites it. Built-in subclasses copy the cached data needed for gradients so later caller mutations do not change that state.

#### Standard Error

Base `forward` and `backward` raise `NotImplementedError`. Built-in subclasses raise `RuntimeError` if `backward` is called before a successful forward.


### CNNTutorial.loss_function.CrossEntropyLoss

#### Info

Compute batch-mean cross-entropy from class costs. Lower logits indicate more likely classes.

#### Type

Callable class. Inheritance: `CrossEntropyLoss(LossFunction)`.

#### Argument

Constructor: `CrossEntropyLoss()`.

`forward(logits, labels)` / `loss(logits, labels)`:

- `logits`: NumPy array `(B, C)`, with positive `B` and `C`; finite real
  values are expected, but only the array type and shape are checked.
- `labels`: integer class indices `(B,)`, each in `[0, C)`; the loss currently
  converts them with `np.asarray` without explicit shape or index checks.

#### Output

Mean negative log probability of the labeled classes, computed using
`softmax(-logits)` inside the loss. `backward()` returns the gradient with
respect to logits: `(one_hot(labels) - softmax(-logits)) / B`.

#### Edge Cases

The computation shifts each row before exponentiation for numerical stability.
The loss caches only the most recent forward state. The model's final layer
should output raw class costs; a separate `SoftMax` layer is not used.

#### Standard Error

`TypeError`: `logits` is not a NumPy array.
`ValueError`: `logits` is not a non-empty two-dimensional array.
`RuntimeError`: `backward()` is called before a successful forward.
Invalid label values may produce native NumPy errors.


### CNNTutorial.loss_function.MSE

#### Info

Compute mean squared error for continuous predictions.

#### Type

Callable class. Inheritance: `MSE(LossFunction)`.

#### Argument

Constructor: `MSE()`.

`forward(logits, labels)` / `loss(logits, labels)` accepts numeric arrays or
array-like values with the same non-empty shape. For this regression loss,
`logits` means predictions and `labels` means continuous targets.

#### Output

Returns `mean((predictions - targets) ** 2)` as a Python float, averaging
over every element. `backward()` returns
`2 * (predictions - targets) / predictions.size` with the input shape.

#### Edge Cases

Inputs are converted to floating-point arrays. Their shapes must match;
NumPy broadcasting between different shapes is not used. The last forward
call determines the cached gradient.

#### Standard Error

`ValueError`: Inputs have different shapes or contain no elements.
`RuntimeError`: `backward()` is called before a successful forward.


## Module: CNNTutorial.filter_bank

### CNNTutorial.filter_bank.steering_equation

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


### CNNTutorial.filter_bank.normalized_format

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

Requires a `Kernel` with a non-`None` gain. Rounding only recovers meaningful integer coefficients when `kernel * gain` represents integers.

#### Standard Error

Raises `ValueError` if the kernel gain is missing; unsupported inputs may produce native Python or NumPy errors.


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

A square matrix of signed normal coefficients with standard deviation `sqrt(2 / (C_in * K * K))`.

#### Type

Class.

Inheritance: `RandKernel(Kernel)`.

#### Argument

`K=3`, `C_in=1`, `seed=None`.

#### Output

`RandKernel` with shape `(K, K)`.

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

### CNNTutorial.training.TrainClassification

#### Info

Optimize image-classification parameters from a COCO dataset directory.

#### Type

Class that trains during construction; the metric history is stored in `trainer.history`.

#### Argument

- `model`: `Network` outputting raw class logits `(B, C)`; smaller values indicate more likely classes
- `dataset_dir`: path to a COCO dataset with `train/`, `test/`, and matching annotation JSON files
- `dataloader`: loader class used to create train and validation batches; `COCODataLoader` by default
- `num_epochs`: number of training epochs, 5 by default; must be positive
- `learning_rate`: positive gradient descent step size, 0.5 by default
- `weight_decay`: non-negative L2 weight decay coefficient, 0.001 by default
- `loss_function`: `LossFunction` instance, `None` by default to create a fresh
  `CrossEntropyLoss`. Calling it with `(logits, labels)` computes mean
  loss and caches forward state. `backward()` returns the mean loss gradient
  with respect to the cached logits, with the same shape. Used for
  both training and validation loss. Custom losses subclass `LossFunction` and
  implement `forward(logits, labels)` and `backward()`.
- `validation_fraction`: fraction of the original train set reserved for validation, 0.2 by default
- `batch_size`: positive integer number of samples per batch, 32 by default
- `shuffle`: whether to shuffle training samples each epoch, `True` by default
- `seed`: seed for the train/validation split and training order, `None` by default; the split uses 50 when omitted
- `label_field`: annotation field used as the class label, `category_id` by default
- `freeze`: layer or iterable of layers to freeze for this call, e.g.
  `[model[0][1], model[2]]`; nested networks are frozen recursively.
  Gradients still propagate, but weights and biases are not updated
  or decayed. `None` freezes no layers.
- `out_dir`: optional directory for `model_weights.npz`; `None` skips saving

#### Output

`trainer.history` contains per-epoch `loss`, `accuracy`, `validation_loss`, and
`validation_accuracy` lists. Losses are weighted by sample count; accuracies
are fractions in `[0, 1]`. The model is trained in place.

#### Edge Cases

Mutates model parameters and prints epoch progress. Training uses the train subset, and validation runs after each epoch. Loss excludes weight decay. Freeze uses object identity and recursively expands nested networks; frozen layers still transmit gradients. CrossEntropyLoss computes `softmax(-logits)` and its score gradient internally.

#### Standard Error

Explicitly raises `TypeError`, `ValueError` for invalid model, loader, and loss types and for nonpositive epoch counts or learning rates and negative weight decay. `COCODataLoader` checks split, validation fraction, batch size, and label field; unchecked inputs may produce native Python or NumPy errors.


#### test_model_accuracy


## Module: CNNTutorial.dataset_generator

### CNNTutorial.dataset_generator.ColorShapeDataset

#### Info

Generate a dataset containing training images and transformed test images of colored shapes in COCO format. `category_id` labels shapes and `color_id` labels colors.

#### Type

Function.

#### Argument

- `out_dir`: output dataset directory, `ColorShapeDataset` by default
- `n_samples`: number of clean training images, 32000 by default
- `n_test_samples`: number of transformed test images, 4000 by default
- `seed`: random seed for reproducible images and transformations, 50 by default
- `plot_grid`: whether to save a grid of training examples as `samples_q1.png`, `False` by default
- `size`: width and height of each square image in pixels, 64 by default

#### Output

`Path` to the generated `ColorShapeDataset` directory with COCO `train/`,
`test/`, and `annotations/` layout.

#### Edge Cases

Each image draws one of three shapes (circle, triangle, square) in one of eight colors. Training images are clean; test images are postprocessed with a random transform recorded in the annotation `postprocessing` field. Bounding boxes and segmentation are empty because they are not annotated.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `n_samples`, `n_test_samples`, and `size`; unchecked inputs may produce native Python or NumPy errors.


#### test_color_shape_dataset_zero_training_images

#### test_color_shape_dataset_zero_test_images

#### test_color_shape_dataset_size_one

#### test_color_shape_dataset_size_bool


### CNNTutorial.dataset_generator.LineDataset

#### Info

Generate a dataset containing vertical and horizontal line images in COCO format.

#### Type

Function.

#### Argument

- `out_dir`: output dataset directory, `LineDataset` by default
- `seed`: random seed for reproducible lines and train/test assignment, 50 by default
- `size`: width and height of each square image in pixels, 64 by default
- `variance`: variance of the Gaussian pixel noise added before clipping, 0.01 by default
- `images_per_class`: total images generated for each line direction, 100 by default
- `training_per_class`: images per direction assigned to train, 80 by default
- `min_line_width`: minimum line width in pixels, 2 by default
- `max_line_width`: maximum line width in pixels, 3 by default
- `min_aspect_ratio`: minimum line length-to-width ratio, 7 by default

#### Output

`Path` to the generated `LineDataset` directory with COCO `train/`, `test/`,
and `annotations/` layout.

#### Edge Cases

Each direction (vertical, horizontal) generates `images_per_class` images, of which `training_per_class` are training and the remainder are test. Test images use the same drawing process with no postprocessing. Gaussian noise with the configured variance is added and clipped before saving. Each annotation records the line bounding box and segmentation. The maximum width is capped so a line can satisfy `min_aspect_ratio` within `size`.

#### Standard Error

Explicitly raises `ValueError`. Explicit checks cover `images_per_class`, `training_per_class`, `min_aspect_ratio`, and the size required to fit a line; unchecked inputs may produce native Python or NumPy errors.


#### test_line_dataset_zero_images_per_class

#### test_line_dataset_zero_training_per_class

#### test_line_dataset_training_count_exceeds_images

#### test_line_dataset_zero_min_aspect_ratio

#### test_line_dataset_min_width_exceeds_max_width


## Module: CNNTutorial.data_loader

### CNNTutorial.data_loader.COCODataLoader

#### Info

Batch loader for COCO format datasets and classification task.

#### Type

Class.

#### Argument

- `dataset_dir`: path to the COCO format dataset
- `split`: dataset portion to load, `"train"` by default; one of `"train"`, `"validation"`, or `"test"`
- `validation_fraction`: fraction of the train set reserved for validation, 0.2 by default; between 0 and 1
- `batch_size`: maximum number of images per batch, 32 by default
- `shuffle`: whether to randomize loading order, `True` by default
- `seed`: random seed for reproducible splitting and loading order, `None` by default; the train/validation split uses 50 when omitted
- `label_field`: annotation field used as each image's target, `category_id` by default
- `encode_labels`: whether to map target values to zero-based class indices, `True` by default

#### Output

An iterable producing `(images, labels)` batches. `images` has shape
`(B, C, H, W)` with float pixel values; `labels` is an integer array of class
indices when `encode_labels` is `True`, otherwise a float array of raw label
values.

#### Edge Cases

The train and validation splits both derive from the train set, partitioned by `validation_fraction` with the split seed fixed at 50 when `seed` is omitted; the test split derives from the test set. Grayscale images are repeated to three channels and four-channel images are reduced to RGB; integer images are scaled to `[0, 1]`. Class indices are derived from the dataset categories, falling back to the union of annotation values across splits when categories are absent. `len` returns the number of batches including a final partial batch.

#### Standard Error

Explicitly raises `TypeError`, `ValueError`. Explicit checks cover `split`, `validation_fraction`, `batch_size`, and `label_field`; unchecked inputs may produce native Python or NumPy errors.


#### test_coco_dataloader_split_none

#### test_coco_dataloader_split_val

#### test_coco_dataloader_validation_fraction_zero_int

#### test_coco_dataloader_validation_fraction_one_int

#### test_coco_dataloader_validation_fraction_bool

#### test_coco_dataloader_validation_fraction_zero_float

#### test_coco_dataloader_validation_fraction_one_float

#### test_coco_dataloader_batch_size_zero

#### test_coco_dataloader_batch_size_bool

#### test_coco_dataloader_tiny_validation_fraction


## Module: CNNTutorial.error_message_template

### CNNTutorial.error_message_template.format_value_error

#### Info

Standardize validation messages for invalid values in the vision pipeline.

#### Type

Function.

#### Argument

- `name`: Name of the invalid argument.
- `value`: Invalid value received from the caller.
- `expected`: More readable description of the accepted value.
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