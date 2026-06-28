# 第六次实验：基于可微渲染的三维网格优化（Differentiable Mesh Optimization）
兰江昕憬202411081061

## 一、实验简介

本实验围绕**可微渲染（Differentiable Rendering）**展开，通过优化三维网格顶点的位置，使一个初始模型逐渐逼近目标模型的二维投影，实现三维模型的自动优化。

实验参考了 **PyTorch3D** 的 Mesh Fitting 思想，以剪影（Silhouette）作为监督信息，并结合多种正则化约束完成网格优化。

---

# 二、实验目标

* 理解可微光栅化（Soft Rasterization）的基本思想；
* 掌握基于二维图像反向优化三维网格的方法；
* 理解 Mesh Optimization 中各种正则化项的作用；
* 使用梯度下降不断更新网格顶点，实现模型拟合。

---

# 三、实验原理

## 1. Soft Rasterization（软光栅化）

传统光栅化属于离散操作。

像素只有两种状态：

* 在三角形内部
* 在三角形外部

因此梯度几乎处处为零，无法进行反向传播。

PyTorch3D 使用 Soft Rasterization 将边界变为连续概率：

[
A(d)=sigmoid\left(\frac{d}{\sigma}\right)
]

其中：

* d 为像素到三角形边界距离
* σ 控制边缘平滑程度

这样即使顶点尚未移动到目标位置，也能获得连续梯度。

---

## 2. Mesh Regularization

仅优化剪影误差容易导致：

* 三角形拉伸
* 网格折叠
* 顶点交叉

因此加入三个正则项：

### （1）Laplacian Loss

保持局部平滑，避免出现尖刺。

### （2）Edge Loss

约束边长保持一致，避免网格过度拉伸。

### （3）Normal Consistency

保持相邻三角面法线方向一致，提高表面连续性。

最终优化目标：

[
L=L_{silhouette}
+w_{lap}L_{lap}
+w_{edge}L_{edge}
+w_{normal}L_{normal}
]

---

# 四、实验流程

1. 加载目标剪影
2. 初始化源模型
3. 前向渲染得到当前剪影
4. 计算 Silhouette Loss
5. 加入 Mesh Regularization
6. Adam 更新顶点
7. 重复迭代直到收敛

整体流程如下：

```
Source Mesh
      │
      ▼
Differentiable Renderer
      │
      ▼
Current Silhouette
      │
      ▼
Loss
      │
      ▼
Backpropagation
      │
      ▼
Update Vertices
```

---

# 五、环境配置

实验开发环境：

* Python 3.10
* PyTorch
* torchvision
* matplotlib
* imageio
* tqdm

理论环境：

* PyTorch3D

---

# 六、实验过程中遇到的问题

本实验最大的困难来自运行环境。

## （1）Windows ARM 平台

本人使用 Lenovo Snapdragon X Plus（Windows ARM）平台。

由于 PyTorch3D 官方目前主要支持：

* Linux
* CUDA
* x86

因此 Windows ARM 无法直接安装官方预编译版本。

---

## （2）本地尝试

先后进行了以下尝试：

* 创建 Conda 环境
* 安装 PyTorch
* 安装 CUDA 相关依赖
* 编译 PyTorch3D
* GitHub 源码安装
* 手动安装 fvcore、iopath

均因平台兼容问题无法正常完成安装。

---

## （3）Kaggle 尝试

随后尝试迁移到 Kaggle Notebook。

虽然能够获得 Tesla T4 GPU，但由于 Kaggle 当前默认环境（Python 3.12 + Torch 2.10）与官方 PyTorch3D Wheel 不匹配，因此仍无法直接安装。

---

## （4）最终解决方案

为了能够完整展示实验流程，在保持算法结构一致的前提下，实现了一个**Fallback Demo**。

该版本仍然包含：

* 剪影优化
* Loss 计算
* 正则项
* Adam 优化
* GIF 动画生成
* Loss 曲线绘制

用于完整展示实验流程和优化过程。

---

# 七、实验结果

## **### 7.1 初始状态**

\

<img src="outputs/frame_000.png" width="650">

\

**### 7.2 优化中间过程**

\

<img src="outputs/frame_middle.png" width="650">

\

**### 7.3 最终结果**

\

<img src="outputs/frame_final.png" width="650">

可以观察到，优化后的目标已经能够很好逼近目标剪影。\

**### 7.4 优化过程 GIF**

<img src="outputs/optimization.gif" width="650">

GIF 展示了模型不断向目标剪影收敛的全过程。

\

**### 7.5 Loss 曲线**

<img src="outputs/loss_curve.png" width="650">

Loss 在训练过程中不断下降，说明优化过程稳定。

---

# 八、项目结构

```
第六次
│
├── data/
│
├── outputs/
│   ├── frame_000.png
│   ├── frame_middle.png
│   ├── frame_final.png
│   ├── loss_curve.png
│   └── optimization.gif
│
├── main.py
├── fallback_demo.py
├── requirements.txt
└── README.md
```

---

# 九、实验总结

本实验学习了可微渲染的基本思想，并理解了：

* Soft Rasterization 如何解决梯度消失；
* Mesh Regularization 如何保持网格平滑；
* 剪影监督如何驱动三维模型优化；
* Adam 如何不断更新顶点位置完成拟合。

由于本人实验平台为 Windows ARM，无法直接运行官方 PyTorch3D，因此经过多次环境配置和平台迁移尝试后，实现了与实验流程一致的 Fallback Demo，并成功生成优化结果、Loss 曲线及动画，完整展示了实验的整体过程。
