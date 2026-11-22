##
CNN 中除了 **卷积层（convolutional layer）**，还会使用激活层、池化层、归一化层、全连接层等。常见类型如下：

| 层类型 | 英文名称 | 主要作用 | 常见例子 |
|---|---|---|---|
| **卷积层** | Convolutional layer | 利用局部连接和共享权重，提取图像中的特征 | `Conv2D`、深度可分离卷积、空洞卷积 |
| **激活层** | Activation layer | 引入非线性，让网络能够表达复杂的输入与输出关系 | ReLU、Leaky ReLU、GELU、Sigmoid |
| **池化层** | Pooling layer | 聚合局部区域的信息，通常用于降低特征图的空间尺寸 | Max Pooling、Average Pooling |
| **归一化层** | Normalization layer | 调整中间特征的数值分布，通常有助于稳定训练 | Batch Normalization、Layer Normalization、Group Normalization |
| **Dropout 层** | Dropout layer | 训练时随机将部分特征置零，减少过拟合 | Dropout、Spatial Dropout |
| **全连接层** | Fully connected / Dense layer | 将所有输入特征进行加权组合，常用于分类或回归输出 | Linear、Dense |
| **全局池化层** | Global pooling layer | 将每个通道的整张特征图汇总为一个数值 | Global Average Pooling、Global Max Pooling |
| **展平层** | Flatten layer | 将多维特征转换为一维向量，便于接入全连接层 | Flatten |
| **形状调整层** | Reshape layer | 改变张量的形状，不进行特征学习 | Reshape |
| **上采样层** | Upsampling layer | 增大特征图的空间尺寸，常用于分割和图像重建 | 最近邻插值、双线性插值 |
| **转置卷积层** | Transposed convolution layer | 使用可学习的卷积权重进行空间变换，常用于上采样 | `ConvTranspose2D` |
| **填充层** | Padding layer | 在特征图边缘添加数值，控制尺寸和边界处理方式 | Zero Padding、Reflection Padding |
| **特征合并层** | Merge layer | 将不同分支的特征组合起来 | Add（残差相加）、Concatenate（通道拼接） |
| **注意力层** | Attention layer | 根据输入调整不同通道或空间位置的重要程度 | 通道注意力、空间注意力、Self-Attention |

一个简单的 CNN 分类模型可以写成：

```text
输入图像
→ 卷积层 → ReLU → 池化层
→ 卷积层 → ReLU → 池化层
→ 全局平均池化层
→ 全连接层
→ 分类分数（logits）
```

需要区分两点：

- **并非所有层都有可学习参数。** 卷积层和全连接层通常有；ReLU、普通池化层和 Flatten 没有。
- **“输出层”描述的是位置和用途，不是固定的运算类型。** 分类模型可以用全连接层输出 logits，再通过 Softmax 转为类别概率；分割模型则常用卷积层产生逐像素的预测。

##

| Type | subtype | Name |
|---|---|---|
| **12.7 Catalog of Layers** | 12.7.1 Linear Layers | `FC` |
| | 12.7.2 Activation Layers | `ReLu`, `LeakyReLu`, `GELu`, `Tanh` |
| | 12.7.3 Normalization Layers | not implemented |
| | 12.7.4 Output Layers | `SoftMax` |
| **24.2 Convolutional Layers** | 24.2.1 Multi-Input, Multi-Output Convolutional Layers | `Conv` |
| | 24.2.2 Strided Convolution | `Conv`（`stride > 1`） |
| | 24.2.3 Dilated Convolution | not implemented |
| | 24.2.4 Low-Rank Filters | not implemented |
| | 24.2.5 Downsampling and Upsampling Layers | `DownSample`, `UpSample` |
| **24.3 Nonlinear Filtering Layers** | 24.3.1 Pooling Layers | `MaxPool`, `MeanPool` |
| | 24.3.2 Global Pooling Layers | `GlobalAveragePool` |
| | 24.3.3 Local Normalization Layers | not implemented |

§24.2 将卷积层视为具有特定权重结构的线性层。表格在 §24.2 下列出 `Conv` 的具体类别。[textbook.txt §24.2](textbook.txt#L126)
