# EC602 Final Project Report

Name: Yancheng Zhou, ycz02@bu.edu

Track: 2, A CNN Tutorial Library based on Numpy

## 1. Introduction

Convolutional neural networks (CNN) is a neural net architecture that is widely used in processing visual signals. It is usually an important and early chapter in a computer vision textbook, such as the textbook used in EC500 "Foundation of Computer Vision", because by studying CNN, students can utilize their knowledge regarding image frequency-domain processing to learn modern deep-learning architectures such as ResNet; furthermore, once they are familiar with CNN architecture, they can better understand other architectures widely used in computer vision, such as vision transformer (ViT). However, due to the existence of mature large scale models made by big companies, such as DINOv3, SAM, DepthAnything, instead of build-train-evaluate a model from scratch, using those large models as a frozen backbone and adding a small MLP is what a student would do for their semester project.

By providing the CNN tutorial library based on Numpy, I want to allow users to have more experience in build and train a model from scratch. In particular, I hope to provide a tool that is similar to a subset of PyTorch and Pillow. It is less flexibility but easier to use. In addition, this tool will more directly test students' understanding of how data tensors change shape as it flows in a model.

## 2. Features

In this section, I will divide the workflow of training a model into 3 parts. They are data preparation, model building and evaluation.

### 2.1 Implemented Features

#### 2.1.1 Data Preparation

Importance and difficulty of data preparation is often underestimated by someone who first learn computer vision. For this tutorial library, in order to allow users to spend more time on building the CNN, a dataloader which reads Common Objects in Context (COCO) formatted dataset and returns batches, two dataset generators which generate a COCO formatted dataset containing random colored shapes and randomly oriented lines are provided. Following table shows detailed information about these three features.

| Feature | Module | API |
|---|---|---|
| Colored Shape Dataset Generator [2] | `dataset_generator.py` | `ColorShapeDataset` |
| Line Dataset Generator [1] | `dataset_generator.py` | `LineDataset`[1] |
| COCO Dataloader | `data_loader.py` | `COCODataLoader` |

*Table 1.* Implemented features in the data preparation stage

#### 2.1.2 Model Building

Model building is the most important part of this CNN Tutorial Library. Two modules are related with the model building part, one is `layers.py` and the other one is `filter_bank.py`. In `layers.py`, a base class `Layer` is first defined, and then, different kinds of layers, such as convolution layers, pooling layers and activation layers are implemented as subclass of `Layer`. Among these layers, some are highly customizable; for example, `Conv` takes a user defined filter_bank as its initial weights, and some are less flexible, such as `ReLu`. Users can also define a nested layer which consists multiple single layer.

In `filter_bank.py`, users can use predefined or self defined kernels to build filters, and use these filters to build filter bank, which serves as initial weights of a `Conv` layer. To organize the concepts of kernel, filter, and filter bank into a clear hierarchy, `Kernel`, `Filter`, and `FilterBank` are all subclasses of `numpy.ndarray`. A `Filter` is built by stacking `Kernel` objects, and a `FilterBank` is built by stacking Filter objects. For the 6 predefined kernels, they are either an important section in the textbook, such as `Gabor`, or is studied in depth in EC500's homework, such as the utilization of `Binomial` kernel in the process of generating Gaussian pyramids.

| Feature | Module | API |
|---|---|---|
| Base layer class (forward/backward/step interface) | `layers.py` | `Layer` |
| Nested network of layers | `layers.py` | `Network` |
| Convolution layer | `layers.py` | `Conv` |
| Batch normalization | `layers.py` | `BatchNorm` |
| Activation layers | `layers.py` | `ReLu`, `LeakyReLu`, `GELu`, `Tanh` |
| Pooling layers | `layers.py` | `MaxPool`, `MeanPool` |
| Spatial downsampling / upsampling | `layers.py` | `DownSample`, `UpSample` |
| Global average pooling | `layers.py` | `GlobalAveragePool` |
| Fully connected layer | `layers.py` | `FC` |
| Kernel base class (subclass of `np.ndarray`) | `filter_bank.py` | `Kernel` |
| Filter built from kernels | `filter_bank.py` | `Filter` |
| Filter bank built from filters | `filter_bank.py` | `FilterBank` |
| Predefined kernels (subclasses of `Kernel`) | `filter_bank.py` | `Binomial`, `Box`, `RandKernel`, `Gabor`, `SobelFeldman`, `Laplacian` |
| Kernel steering / normalization helpers | `filter_bank.py` | `steering_equation`, `normalized_format` |

*Table 2.* Implemented features in the model building stage

#### 2.1.3 Training and Evaluation

For different computer vision tasks, training and evaluation stage are different. In module `training.py` and, a predefined training loop focused on classification is provided. Users can choose built in criterions from `loss_function.py`, or use a self defined loss function and pass it into the predefined training loop. The predefined training loops takes tunable hyperparameters (`num_epochs`, `learning_rate`, `weight_decay`, `batch_size`, `validation_fraction`, `shuffle`) that let users easily try different settings and observe how each change affects the result of training. The weight of the trained model is saved as a `.npz` file.

| Feature | Module | API |
|---|---|---|
| Loss function base class | `loss_function.py` | `LossFunction` |
| Cross entropy loss (classification) | `loss_function.py` | `CrossEntropyLoss` |
| Mean squared error (regression) | `loss_function.py` | `MSE` |
| Classification training loop | `training.py` | `TrainClassification` |

*Table 3.* Implemented features in the training and evaluation stage

### 2.2 To Be Implemented Features

#### 2.2.1 Data Augmentation Tools

One important learning goal in computer vision is to overcome the domain gap between the training distribution and test distribution, and data augmentation is one of the most common methods to achieve this goal. In order to help user quickly understand effect of data augmentation using different data transform on the training result, it would be helpful to have a module containing basic data transform method like mirroring and color jitter and some advanced data transform such as adding gaussian perturbation to latent layer of a variational autoencoder.

#### 2.2.2 Network Visualization

Although one can generate feature map of a layer output with the current version of CNN Tutorial Library, having an observer module that is inserted in user defined model and generate feature map in each training loop might be helpful. As the textbook stated, one important part of developing a system is to have tools to prove, understand and debug it.

#### 2.2.3 Regression Task

Currently, the library has predefined training loop for classification, which is the task that predicts labels with discrete values. For future development, implementing a training loop for regression task, which is predicting labels with continuous values should be done.

#### 2.2.4 Residual Blocks

Residual connection is the core building block of ResNet, as adding an identity shortcut lets gradients flow through very deep networks. The current library can nest layers in a `Network` but has no skip connection, so a `ResidualBlock` layer computing `y = F(x) + x` could be implemented in the future.

#### 2.2.5 A Library Using Threads

Calculations related with convolution using CPUs is slow. While during each epoch, each batch is processed independently except layers like batch normal. Thus, if parallel computation is realized, the running speed of a program using this CNN Tutorial Library based on numpy could be further improved.

## 3. Development Decisions

### 3.1 Kernel, Filter, and FilterBank Inherited From `numpy.ndarray`

During the development, instead of representing the filter bank, which is the initial weights of convolution layer, directly as `numpy.ndarray` objects, I decided to first defines 3 ndarray subclasses — Kernel, Filter, and FilterBank, and builds them starting from defining 2D kernels, assembling kernels into a filter and filters into a FilterBank. This design makes the hierarchy from a two-dimensional kernel to the full output-channel weights explicit, so users can see how a CNN's convolutional weights are organized. It also helps users connect image-processing experience to CNNs, since the kernel is already a familiar concept in traditional image processing. Moreover, defining kernel, filter, and filter bank as ndarray subclasses rather than `numpy.ndarray` also makes error checking an easier task. Each class's `__new__` checks the dimensions specific to its level in the hierarchy. For example, kernels should have square 2D shape, filters should have square kernels with same size, and filter banks need to check if numbers of filters matches the numbers of output channels.

### 3.2 Choosing COCO Format as Input of Library's Default Dataloader

There are many different formats of dataset encountered by a EC500 students; for example the Caltech-UCSD Birds-200-2011 Dataset, using `.txt` file for annotation, in one of the homework, the CSIRO Biomass dataset, using `.csv` file for annotation, in my course project, and the COCO style dataset. The reason why I choose COCO formatted dataset as library's default dataloader is that it uses `.json` for annotation [2]. I prefer `.json` over other file format for annotation storing, because a single image's annotation is nested (bounding box is an array with `len=4`), variable in length (segmentation polygons have no fixed point count), and heterogeneous (numbers, booleans, and arrays side by side). JSON is capable of representing these structures directly. For other annotation file format, such as `.csv`, they usually store data in a flat 2D table, where each cell only contains a single scalar. Thus, nested or variable in length annotations do not fit this structure and would be forced into string encoded columns or a rigid column layout. Moreover, `.json` has a strictly defined syntax and an explicit type system, so an invalid annotation will be rejected immediately during parsing.

## AI Log

### 1. Concept Learning and Design Discussion

1. Create a classification table mapping the implemented and unimplemented layers to the textbook chapters.
2. Discuss why convolution is mathematically a structured linear transformation even though the textbook presents it in a dedicated convolution chapter.
3. Explain why `ReLu.backward()` must preserve the negative gradients at positions with positive inputs.
4. Distinguish `BatchNorm`'s learnable parameters from its running mean and running variance.
5. Discuss how the layers of a nested `Network` participate in forward propagation, backpropagation, and parameter updates.

### 2. Code Implementation and Refactoring

1. Reimplement convolution using window unfolding and matrix multiplication.
2. Unify the layer forward interface to use the `X_in` / `X_out` naming.
3. Add and propagate `train()` / `eval()` mode switching to `Layer` and `Network`.
4. Add optional `.npz` weight export to the training pipeline.
5. Remove the no-longer-used `catalog()` method.
6. Revise the input type check for `LeakyReLu.alpha`.
7. Changed generated COCO annotations to use an empty bbox.
8. Build toy example ResNet model.
9. Moved image downsampling into the model.

### 3. Debugging and Performance Optimization

1. Find the bug where `Layer.__call__` still references the old variable `x` after the parameter was renamed.
2. Point out that using `clip` to handle `ReLu`'s upstream gradients incorrectly drops the negative gradients.
3. Locate the problem where `BatchNorm` predictions depend on other images in the same batch when validation still uses the current batch statistics.
4. Check whether all nested `BatchNorm` layers switch mode along with the model.
5. Compare the numerical results of convolution before and after optimization using different kernel, stride, and padding combinations.
6. Measure the speed of the convolution layer after window unfolding, and record the additional memory overhead of caching the unfolded windows.
7. Compare the runtime of `np.clip` versus `np.maximum` for implementing ReLU in the project environment.

## Link to Video Presentation

```
[https://drive.google.com/file/d/1QOsEDpQzsPPdLvdtFmWJ8sJpr2s10bzv/view?usp=sharing](https://drive.google.com/file/d/1yN1fJXSLRvZTAVPC4NfWHyvukuxK9cUA/view?usp=sharing)
```

## Reference

1. Torralba, Antonio, Phillip Isola, and William T. Freeman. *Foundations of computer vision.* MIT Press, 2024.
2. Wei Lun Chao, *BU EC500 Homework 4 Programming Set*, GitHub repository, Accessed: Dec. 10, 2026. [Online]. Avaliable: https://github.com/pujols/BU_EC_500_Computer_Vision_AU26/tree/main/HW_4_programming_set/HW_4_programming.
3. Wei Lun Chao, *BU EC500 Homework 5 Programming Set*, GitHub repository, Accessed: Dec. 10, 2026. [Online]. Avaliable: 
https://github.com/pujols/BU_EC_500_Computer_Vision_AU26/tree/main/HW_5_programming_set/HW_5_programming.
