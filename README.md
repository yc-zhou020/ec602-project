# CNNTutorial Library

## Introduction

Convolutional neural networks (CNN) is a neural net architecture that is widely used in processing visual signals. It is usually an important and early chapter in a computer vision textbook, such as the textbook used in EC500 "Foundation of Computer Vision", because by studying CNN, students can utilizing their knoweledge regarding image frequency-domain processing to learn modern deep-learning architectures such as ResNet; furthurmore, onece they are familiared with CNN architecture, they can better understand other architectures widly used in computer vision, such as vision transformer (ViT). However, due to the existance of mature large scale models made by big companies, such as DINOv3, SAM, DepthAnything, instead of build-train-evaluate a model from scratch, using those large models as a frozen backbone and adding a small MLP is what a student would do for their semester project.

By providing the CNN tutorial library based on Numpy, I want to allow users to have more experience in build and train a model from scratch. In particular, I hope to provide a tool that is similar to a subset of PyTorch and Pillow. It is less flexibility but easier to use. In addition, this tool will more directly test students' understanding of how data tensors change shape as it flows in a model.

## Installation

With Git and uv installed, clone the repository and install CNNTutorial and its dependencies into the project's virtual environment (Python 3.14 or later is required):

```bash
git clone https://github.com/yc-zhou020/ec602-project.git
cd ec602-project
uv sync
```

## Modules

```text
src/
└── CNNTutorial/
    ├── __init__.py
    ├── data_loader.py
    ├── dataset_generator.py
    ├── error_message_template.py
    ├── filter_bank.py
    ├── layers.py
    ├── loss_function.py
    └── training.py
```

## Features

| Stage | Feature | Module | API |
|---|---|---|---|
| Data Preparation | Colored Shape Dataset Generator | `dataset_generator.py` | `ColorShapeDataset` |
| Data Preparation | Line Dataset Generator | `dataset_generator.py` | `LineDataset` |
| Data Preparation | COCO Dataloader | `data_loader.py` | `COCODataLoader` |
| Model Building | Base layer class (forward/backward/step interface) | `layers.py` | `Layer` |
| Model Building | Nested network of layers | `layers.py` | `Network` |
| Model Building | Convolution layer | `layers.py` | `Conv` |
| Model Building | Batch normalization | `layers.py` | `BatchNorm` |
| Model Building | Activation layers | `layers.py` | `ReLu`, `LeakyReLu`, `GELu`, `Tanh` |
| Model Building | Pooling layers | `layers.py` | `MaxPool`, `MeanPool` |
| Model Building | Spatial downsampling / upsampling | `layers.py` | `DownSample`, `UpSample` |
| Model Building | Global average pooling | `layers.py` | `GlobalAveragePool` |
| Model Building | Fully connected layer | `layers.py` | `FC` |
| Model Building | Kernel base class (subclass of `np.ndarray`) | `filter_bank.py` | `Kernel` |
| Model Building | Filter built from kernels | `filter_bank.py` | `Filter` |
| Model Building | Filter bank built from filters | `filter_bank.py` | `FilterBank` |
| Model Building | Predefined kernels (subclasses of `Kernel`) | `filter_bank.py` | `Binomial`, `Box`, `RandKernel`, `Gabor`, `SobelFeldman`, `Laplacian` |
| Model Building | Kernel steering / normalization helpers | `filter_bank.py` | `steering_equation`, `normalized_format` |
| Training and Evaluation | Loss function base class | `loss_function.py` | `LossFunction` |
| Training and Evaluation | Cross entropy loss (classification) | `loss_function.py` | `CrossEntropyLoss` |
| Training and Evaluation | Mean squared error (regression) | `loss_function.py` | `MSE` |
| Training and Evaluation | Classification training loop | `training.py` | `TrainClassification` |
