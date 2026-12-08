# EC602 Final Project Report

Name: Yancheng Zhou ycz02@bu.edu

Track: 2, A CNN Tutorial Library based on Numpy

## Introduction

Convolutional neural networks (CNN) is a neural net architecture that is widely used in processing visual signals. It is usually an important and early chapter in a computer vision textbook, such as the textbook used in EC500 "Foundation of Computer Vision", because by studying CNN, students can utilizing their knoweledge regarding image frequency-domain processing to learn modern deep-learning architectures such as ResNet; furthurmore, onece they are familiared with CNN architecture, they can better understand other architectures widly used in computer vision, such as vision transformer (ViT). However, due to the existance of mature large scale models made by big companies, such as DINOv3, SAM, DepthAnything, instead of build-train-evaluate a model from scratch, using those large models as a frozen backbone and adding a small MLP is what a student would do for their semester project.

By providing the CNN tutorial library based on Numpy, I want to allow users to have more experience in build and train a model from scratch. In particular, I hope to provide a tool that is similar to a subset of PyTorch and Pillow. It is less flexibility but easier to use. In addition, this tool will more directly test students' understanding of how data tensors change shape as it flows in a model.

## Features

In this section, I will devide the workflow of training a model into 3 parts. They are data preperation, model building and evaluation.

### Implemented Features


1. 

