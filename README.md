# 在 Fashion-MNIST 数据集下的不同优化器的图像分类效果

## 📋 项目简介

本项目基于 Fashion-MNIST 数据集，系统性地比较不同优化器（SGD、SGDM、Adagrad、RMSProp、Adam）在 ResNet 模型上的图像分类效果。项目通过控制变量法设计了多组对比实验，包括：

1. **优化器对比实验（train_resnet18）**：比较 5 种优化器在相同模型上的表现
2. **模型深度对比实验(train_resnets)**：比较不同深度的 ResNet 模型（18、34、50、101、152层）
3. **学习率对比实验(train_lr)**：比较不同学习率对训练效果的影响
4. **Flooding 正则化实验(loss_b)**：测试 Flooding 损失函数中不同参数的效果

### 项目特点

- ✅ **代码结构清晰**：采用模块化设计，公共功能提取到 `utils.py`
- ✅ **注释详细完整**：所有类、函数都有详细的文档字符串
- ✅ **实验设计科学**：使用控制变量法，确保实验结果的可靠性
- ✅ **可视化支持**：使用 TensorBoard 记录训练过程，便于分析对比
- ✅ **易于扩展**：模块化设计便于添加新的实验或修改配置

---

## 🏗️ 项目架构

### 代码组织结构

```
FashionMNIST_homework/
│
├── model.py              # ResNet 模型定义（核心模块）
├── utils.py              # 公共工具函数（数据加载、评估）
├── train_resnet18.py     # 优化器对比实验（主实验）
├── train_resnets.py      # 模型深度对比实验
├── train_lr.py           # 学习率对比实验
├── loss_b.py             # Flooding 损失函数实验
├── test_version.py       # 环境检查脚本
│
├── data/                 # 数据集目录
│   └── FashionMNIST/
│       └── raw/          # 原始数据文件（仅压缩文件）
│
├── checkpoints/          # 模型检查点目录
│   └── trained_resnet18_*.pth  # 训练好的模型权重
│
└── runs/                 # TensorBoard 日志目录
    ├── resnet18_up/      # 优化器对比实验日志
    ├── models/           # 模型深度对比实验日志
    ├── lr/               # 学习率对比实验日志
    └── loss_b/           # Flooding 实验日志
```

### 模块依赖关系

```
train_*.py (训练脚本)
    ├── model.py (模型定义)
    │   ├── BasicBlock (基础残差块)
    │   ├── Bottleneck (瓶颈残差块)
    │   └── ResNet (主网络类)
    │
    └── utils.py (工具函数)
        ├── get_data_loaders() (数据加载)
        └── evaluate_model() (模型评估)
```

---

## 📁 文件详细说明

### 核心模块

#### 1. `model.py` - ResNet 模型定义

**功能**：定义了完整的 ResNet 架构，支持多种深度的网络。

**主要类和函数**：

- **`BasicBlock` 类**
  - **作用**：ResNet 基础残差块，用于 ResNet18 和 ResNet34
  - **结构**：两个 3×3 卷积层 + 残差连接
  - **特点**：通道扩展系数为 1（不扩展通道数）
  - **方法**：
    - `__init__(in_planes, planes, stride=1)`：初始化残差块
    - `forward(x)`：前向传播，实现残差连接

- **`Bottleneck` 类**
  - **作用**：ResNet 瓶颈残差块，用于 ResNet50/101/152
  - **结构**：1×1 卷积（降维）→ 3×3 卷积（特征提取）→ 1×1 卷积（升维）+ 残差连接
  - **特点**：通道扩展系数为 4（输出通道数是中间层的 4 倍），减少计算量
  - **方法**：
    - `__init__(in_planes, planes, stride=1)`：初始化瓶颈块
    - `forward(x)`：前向传播，实现瓶颈结构和残差连接

- **`ResNet` 类**
  - **作用**：ResNet 主网络类，构建完整的 ResNet 架构
  - **结构**：初始卷积层 → 4个残差层 → 全局平均池化 → 分类层
  - **适配**：已适配 Fashion-MNIST（1通道输入，28×28图像）
  - **方法**：
    - `__init__(block, num_blocks, num_classes=10)`：初始化网络
    - `_make_layer(block, planes, num_blocks, stride)`：构建残差层
    - `forward(x)`：前向传播，完成图像分类

- **模型构建函数**
  - `ResNet18()`：构建 18 层 ResNet（使用 BasicBlock，[2,2,2,2]）
  - `ResNet34()`：构建 34 层 ResNet（使用 BasicBlock，[3,4,6,3]）
  - `ResNet50()`：构建 50 层 ResNet（使用 Bottleneck，[3,4,6,3]）
  - `ResNet101()`：构建 101 层 ResNet（使用 Bottleneck，[3,4,23,3]）
  - `ResNet152()`：构建 152 层 ResNet（使用 Bottleneck，[3,8,36,3]）

**技术要点**：
- 残差连接：解决深度网络的梯度消失问题
- 自适应池化：适配不同输入尺寸
- 批归一化：加速训练并提高稳定性

---

#### 2. `utils.py` - 公共工具函数模块

**功能**：提供数据加载和模型评估等通用功能，避免代码重复。

**主要函数**：

- **`get_data_loaders(batch_size=128, test_batch_size=100)`**
  - **作用**：获取 Fashion-MNIST 数据加载器
  - **参数**：
    - `batch_size`：训练批次大小（默认 128）
    - `test_batch_size`：测试批次大小（默认 100）
  - **返回**：`(train_loader, test_loader)` 元组
  - **功能**：
    - 数据预处理：随机水平翻转（训练集）、归一化
    - 自动下载数据集（如果不存在）
    - 创建 DataLoader 对象

- **`evaluate_model(model, test_loader, device)`**
  - **作用**：评估模型性能，计算多个评估指标
  - **参数**：
    - `model`：待评估的模型
    - `test_loader`：测试数据加载器
    - `device`：计算设备（CPU 或 GPU）
  - **返回**：`(precision, recall, accuracy, f1)` 元组
  - **功能**：
    - 计算准确率（Accuracy）
    - 计算精确率（Precision，宏平均）
    - 计算召回率（Recall，宏平均）
    - 计算 F1 分数（F1 Score，宏平均）

**技术要点**：
- 统一的数据预处理流程
- 标准化的模型评估接口
- 支持 CPU 和 GPU 计算

---

### 实验脚本

#### 3. `train_resnet18.py` - 优化器对比实验（主实验）

**功能**：比较 5 种优化器在 ResNet18 上的性能表现。

**实验设计**：
- **模型**：ResNet18（固定）
- **优化器**：
  - SGD：学习率 0.001，无动量
  - SGDM：学习率 0.001，动量 0.9
  - Adagrad：学习率 0.01
  - RMSProp：学习率 0.01
  - Adam：学习率 0.001
- **训练设置**：100 epochs，批次大小 128

**主要函数**：

- **`train_model(optimizer, model, train_loader, test_loader, criterion, idx, epochs)`**
  - **作用**：训练模型并记录训练过程
  - **功能**：
    - 执行前向传播、损失计算、反向传播
    - 每个 epoch 评估训练集和测试集性能
    - 将指标记录到 TensorBoard
    - 打印训练进度

**输出**：
- 训练日志：`runs/resnet18_up/{优化器名称}/`
- 模型文件：`checkpoints/trained_resnet18_{优化器名称}.pth`

**实验目的**：找出在 Fashion-MNIST 数据集上表现最好的优化器。

---

#### 4. `train_resnets.py` - 模型深度对比实验

**功能**：比较不同深度的 ResNet 模型在相同训练设置下的性能。

**实验设计**：
- **模型**：ResNet18、34、50、101、152（变量）
- **优化器**：Adagrad（固定，学习率 0.01）
- **训练设置**：100 epochs，批次大小 128

**主要函数**：

- **`train_model(optimizer, model, train_loader, test_loader, criterion, idx, epochs)`**
  - **作用**：训练不同深度的 ResNet 模型
  - **功能**：与 `train_resnet18.py` 中的函数相同

**输出**：
- 训练日志：`runs/models/{模型名称}/`
- 不保存模型文件（仅用于性能对比）

**实验目的**：分析网络深度对模型性能的影响，找出最适合的模型深度。

---

#### 5. `train_lr.py` - 学习率对比实验

**功能**：比较 SGDM 和 Adagrad 在不同学习率下的性能表现。

**实验设计**：
- **模型**：ResNet18（固定）
- **优化器**：
  - SGDM：学习率 0.1、0.01、0.001（动量 0.9）
  - Adagrad：学习率 0.1、0.01、0.001
- **训练设置**：100 epochs，批次大小 128

**主要函数**：

- **`train_model(optimizer, model, train_loader, test_loader, criterion, idx, epochs)`**
  - **作用**：训练模型并记录测试集指标
  - **功能**：
    - 仅记录测试集指标（不记录训练集）
    - 根据优化器类型设置 TensorBoard 标签

**输出**：
- 训练日志：`runs/lr/{优化器}_{学习率}/`
- 不保存模型文件（仅用于性能对比）

**实验目的**：分析学习率对训练效果的影响，找出最优学习率。

---

#### 6. `loss_b.py` - Flooding 损失函数实验

**功能**：测试 Flooding 正则化技术中不同参数 b 的效果。

**Flooding 原理**：
- **公式**：L_flood = |L - b| + b
- **作用机制**：
  - 当 L > b 时：L_flood = L（正常训练）
  - 当 L < b 时：L_flood = 2b - L（梯度反转，防止过拟合）
- **目的**：防止模型过度拟合到训练集，提高泛化能力

**实验设计**：
- **模型**：ResNet18（固定）
- **优化器**：Adagrad（学习率 0.01，固定）
- **Flooding 参数 b**：0.01、0.03、0.06、0.1（变量）
- **训练设置**：100 epochs，批次大小 128

**主要函数**：

- **`train_model(optimizer, model, train_loader, test_loader, criterion, idx, epochs, b)`**
  - **作用**：使用 Flooding 损失函数训练模型
  - **功能**：
    - 计算基础损失（CrossEntropyLoss）
    - 应用 Flooding 变换
    - 执行反向传播和参数更新

**输出**：
- 训练日志：`runs/loss_b/b_{参数值}/`
- 不保存模型文件（仅用于性能对比）

**实验目的**：分析 Flooding 参数 b 对模型泛化能力的影响。

---

#### 7. `test_version.py` - 环境检查脚本

**功能**：检查项目运行所需的依赖库和系统环境。

**主要函数**：

- **`check_python_version()`**：检查 Python 版本和系统信息
- **`check_torch()`**：检查 PyTorch 版本和 CUDA 支持
- **`check_torchvision()`**：检查 torchvision 版本
- **`check_sklearn()`**：检查 scikit-learn 版本
- **`check_tensorboard()`**：检查 tensorboard 版本
- **`check_numpy()`**：检查 NumPy 版本
- **`main()`**：主函数，执行所有检查

**使用方法**：
```bash
python test_version.py
```

**输出**：显示所有依赖库的版本信息，以及 GPU 信息（如果可用）。

---

### 目录说明

#### `data/` - 数据集存储目录

**结构**：
```
data/
└── FashionMNIST/
    └── raw/
        ├── train-images-idx3-ubyte.gz  # 训练集图像（60,000张）
        ├── train-labels-idx1-ubyte.gz  # 训练集标签
        ├── t10k-images-idx3-ubyte.gz   # 测试集图像（10,000张）
        └── t10k-labels-idx1-ubyte.gz   # 测试集标签
```

**说明**：
- 仅保留压缩文件（`.gz`），节省磁盘空间
- PyTorch 会自动解压文件，无需手动解压
- 首次运行训练脚本时会自动下载数据集
- 数据集大小：约 30 MB（压缩后）

**Fashion-MNIST 数据集**：
- **类别数**：10 类（T-shirt、Trouser、Pullover、Dress、Coat、Sandal、Shirt、Sneaker、Bag、Ankle boot）
- **图像尺寸**：28×28 灰度图
- **训练集**：60,000 张
- **测试集**：10,000 张

---

#### `checkpoints/` - 模型检查点目录

**功能**：保存训练完成的模型权重文件。

**文件格式**：
- 文件扩展名：`.pth`
- 文件命名：`trained_resnet18_{优化器名称}.pth`
- 示例：`trained_resnet18_Adam.pth`、`trained_resnet18_SGD.pth`

**说明**：
- 仅 `train_resnet18.py` 会保存模型文件
- 其他实验脚本不保存模型（仅用于性能对比）
- 模型文件可用于：
  - 模型推理
  - 继续训练
  - 模型部署

**模型保存机制**：
- 训练脚本会自动创建 `checkpoints` 目录
- 每个优化器训练完成后，自动保存模型权重
- 保存的是模型的 `state_dict()`（仅权重，不包括模型结构）



---

#### `runs/` - TensorBoard 日志目录

**功能**：存储所有训练过程的 TensorBoard 日志文件。

**目录结构**：
```
runs/
├── resnet18_up/          # 优化器对比实验日志
│   ├── SGD/
│   ├── SGDM/
│   ├── Adagrad/
│   ├── RMSprop/
│   └── Adam/
│
├── models/               # 模型深度对比实验日志
│   ├── resnet18/
│   ├── resnet34/
│   ├── resnet50/
│   ├── resnet101/
│   └── resnet152/
│
├── lr/                   # 学习率对比实验日志
│   ├── SGDM_01/
│   ├── SGDM_001/
│   ├── SGDM_0001/
│   ├── Adagrad_01/
│   ├── Adagrad_001/
│   └── Adagrad_0001/
│
└── loss_b/               # Flooding 实验日志
    ├── b_01/
    ├── b_03/
    ├── b_06/
    └── b_10/
```

**日志内容**：
- 训练/测试损失（Loss）
- 训练/测试准确率（Accuracy）
- 训练/测试精确率（Precision）
- 训练/测试召回率（Recall）
- 训练/测试 F1 分数（F1 Score）

**查看日志**：
```bash
python -m tensorboard.main --logdir=runs
```

---

#### `__pycache__/` - Python 缓存目录

**功能**：存储 Python 字节码缓存文件（`.pyc` 文件）。

**说明**：
- 自动生成，无需手动管理
- 提高 Python 模块导入速度
- 可以安全删除，Python 会在需要时自动重新生成
- 建议在版本控制中忽略（添加到 `.gitignore`）

---

#### `.idea/` - PyCharm IDE 配置目录

**功能**：存储 PyCharm IDE 的项目配置和设置。

**说明**：
- 自动生成，用于保存 IDE 个性化设置
- 如果使用其他 IDE（如 VS Code），此目录不会出现
- 可以安全删除，但会丢失 IDE 的个性化配置
- 建议在版本控制中忽略

---

## 🚀 快速开始

### 环境要求

- **Python**：3.8 或更高版本
- **操作系统**：Windows、Linux、macOS

### 依赖库

- **PyTorch**：深度学习框架
- **torchvision**：计算机视觉工具库
- **scikit-learn**：机器学习库（用于评估指标）
- **tensorboard**：训练可视化工具
- **NumPy**：数值计算库（PyTorch 依赖）

### 安装步骤

#### 1. 克隆或下载项目

```bash
cd FashionMNIST_homework
```

#### 2. 安装依赖

```bash
pip install torch torchvision scikit-learn tensorboard
```

**如果安装后仍然无法使用 tensorboard，请尝试：**
```bash
# 重新安装 tensorboard
pip install --upgrade tensorboard

# 或者使用 conda（如果使用 Anaconda）
conda install tensorboard
```

#### 3. 验证安装（可选但推荐）

```bash
python test_version.py
```

该脚本会检查：
- Python 版本和系统信息
- PyTorch、torchvision、scikit-learn、tensorboard、NumPy 的版本
- GPU 可用性和 CUDA 版本（如果可用）

### 运行实验

#### 主要实验：优化器对比

```bash
python train_resnet18.py
```

**运行结果**：
- 训练 5 个 ResNet18 模型（每个使用不同的优化器）
- 训练日志输出至 `runs/resnet18_up/`
- 训练好的模型保存在 `checkpoints/` 目录

#### 其他实验

```bash
# 模型深度对比
python train_resnets.py

# 学习率对比
python train_lr.py

# Flooding 损失函数实验
python loss_b.py
```

### 查看训练可视化

#### 启动 TensorBoard

```bash
python -m tensorboard.main --logdir=runs
```

**运行后**：
- TensorBoard 会启动一个本地服务器
- 在终端中会显示类似以下信息：
  ```
  TensorBoard 2.x.x at http://localhost:6006/ (Press CTRL+C to quit)
  ```
- 在浏览器中访问显示的地址（通常是 `http://localhost:6006`）即可查看：
  - 训练/测试损失曲线
  - 准确率、精确率、召回率、F1 分数曲线
  - 不同优化器的对比图表

**注意事项**：
- 如果端口 6006 被占用，可以使用 `--port` 参数指定其他端口：
  ```bash
  python -m tensorboard.main --logdir=runs --port=6007
  ```
- 要停止 TensorBoard，按 `Ctrl+C`

---

## 📊 实验设计说明

### 实验 1：优化器对比

**目的**：找出在 Fashion-MNIST 数据集上表现最好的优化器。

**变量**：
- 优化器类型：SGD、SGDM、Adagrad、RMSProp、Adam

**控制变量**：
- 模型架构：ResNet18（固定）
- 训练轮数：100 epochs（固定）
- 批次大小：128（固定）
- 学习率：根据优化器类型设置（SGD/SGDM/Adam: 0.001，Adagrad/RMSProp: 0.01）

**数据预处理优化**（在 `utils.py` 中实现）：
- **训练集预处理**（`transform_train`）：
  - `RandomHorizontalFlip()`：随机水平翻转，增加数据多样性，提高模型泛化能力
  - `ToTensor()`：将 PIL 图像转换为 PyTorch 张量，并自动归一化像素值到 [0, 1]
  - `Normalize((0.5,), (0.5,))`：将像素值从 [0, 1] 归一化到 [-1, 1]，加速训练收敛
- **测试集预处理**（`transform_test`）：
  - `ToTensor()`：保持与训练集一致的格式
  - `Normalize((0.5,), (0.5,))`：使用与训练集相同的归一化参数，确保数据分布一致
- **预处理优化效果**：
  - 数据增强（随机翻转）增加训练样本多样性，减少过拟合风险
  - 归一化加速训练收敛，提高模型训练稳定性
  - 统一的预处理确保训练和测试时数据分布一致，提高模型泛化能力

**评估指标**：
- 测试集准确率
- 测试集损失
- 训练稳定性（通过 TensorBoard 曲线观察）

**如何找出最佳优化器**：

1. **运行实验**
   - 执行 `python train_resnet18.py` 训练所有优化器
   - 训练完成后，每个优化器的模型权重会保存在 `checkpoints/` 目录
   - 训练日志保存在 `runs/resnet18_up/` 目录

2. **使用 TensorBoard 可视化对比**
   - 启动 TensorBoard：`python -m tensorboard.main --logdir=runs`
   - 在浏览器中打开 `http://localhost:6006`
   - 在 TensorBoard 界面中：
     - 切换到 "SCALARS" 标签页
     - 查看 "Accuracy/test" 曲线，比较不同优化器的测试集准确率
     - 查看 "Loss/test" 曲线，比较不同优化器的测试集损失
     - 查看 "F1/test" 曲线，比较不同优化器的 F1 分数
     - 观察训练过程的稳定性（曲线是否平滑，是否有剧烈波动）

3. **分析关键指标**
   - **测试集准确率（Accuracy/test）**：最重要的指标，准确率越高越好
     - 在 TensorBoard 中查看每个优化器在 100 个 epoch 后的最终准确率
     - 记录每个优化器的最高准确率
   - **测试集损失（Loss/test）**：损失越低越好
     - 比较不同优化器的最终损失值
     - 观察损失下降的速度和稳定性
   - **训练稳定性**：
     - 观察曲线是否平滑（波动小表示训练稳定）
     - 检查是否有过拟合现象（训练集准确率远高于测试集准确率）
   - **收敛速度**：
     - 观察哪个优化器更快达到较高的准确率
     - 比较不同优化器达到相同准确率所需的 epoch 数

4. **综合评估**
   - **主要标准**：测试集准确率（权重最高）
   - **次要标准**：训练稳定性、收敛速度、最终损失值
   - **综合判断**：
     - 如果某个优化器的测试集准确率明显高于其他优化器（如超过 1%），则选择该优化器
     - 如果多个优化器的准确率相近（差距小于 0.5%），则考虑：
       - 训练稳定性更好的优化器
       - 收敛速度更快的优化器
       - 最终损失更低的优化器

5. **记录结果**
   - 在 TensorBoard 中，可以同时选择多个优化器的曲线进行对比
   - 记录每个优化器的关键指标：
     - 最终测试集准确率
     - 最终测试集损失
     - 达到 90% 准确率所需的 epoch 数（可选）
     - 训练曲线是否平滑（稳定性评估）

6. **验证结果**
   - 可以多次运行实验验证结果的稳定性
   - 如果时间允许，可以调整学习率等超参数，进一步优化最佳优化器的性能

**示例分析流程**：
```
1. 打开 TensorBoard，查看所有优化器的 Accuracy/test 曲线
2. 记录每个优化器在第 100 个 epoch 的准确率：
   - SGD: 92.5%
   - SGDM: 93.2%
   - Adagrad: 92.8%
   - RMSProp: 93.5%
   - Adam: 93.8%
3. 比较发现 Adam 准确率最高（93.8%）
4. 检查 Adam 的训练曲线是否稳定（曲线平滑）
5. 查看 Adam 的 Loss/test 是否最低
6. 综合判断：Adam 为最佳优化器
```

---

### 实验 2：模型深度对比

**目的**：分析网络深度对模型性能的影响。

**变量**：
- 模型深度：ResNet18、34、50、101、152

**控制变量**：
- 优化器：Adagrad（固定，学习率 0.01）
- 训练轮数：100 epochs（固定）
- 批次大小：128（固定）

**评估指标**：
- 测试集准确率
- 训练时间
- 模型参数量

---

### 实验 3：学习率对比

**目的**：分析学习率对训练效果的影响。

**变量**：
- 优化器类型：SGDM、Adagrad
- 学习率：0.1、0.01、0.001

**控制变量**：
- 模型架构：ResNet18（固定）
- 训练轮数：100 epochs（固定）
- 批次大小：128（固定）

**评估指标**：
- 测试集准确率
- 训练收敛速度
- 训练稳定性

---

### 实验 4：Flooding 正则化

**目的**：分析 Flooding 参数 b 对模型泛化能力的影响。

**变量**：
- Flooding 参数 b：0.01、0.03、0.06、0.1

**控制变量**：
- 模型架构：ResNet18（固定）
- 优化器：Adagrad（固定，学习率 0.01）
- 训练轮数：100 epochs（固定）
- 批次大小：128（固定）

**评估指标**：
- 测试集准确率
- 训练集与测试集准确率差距（过拟合程度）
- 模型泛化能力

---

## 📝 注意事项

1. **数据集下载**：首次运行时会自动下载 Fashion-MNIST 数据集到 `data/` 目录
2. **数据文件管理**：项目仅保留压缩文件（`.gz`），PyTorch 会自动解压。解压后的文件已删除以节省空间
3. **代码结构优化**：所有训练脚本使用 `utils.py` 中的公共函数，减少了代码重复，提高了可维护性
4. **GPU 支持**：代码会自动检测并使用 GPU（如果可用），否则使用 CPU
5. **训练时间**：每个模型训练 100 个 epoch，根据硬件配置可能需要较长时间
   - CPU 训练：每个模型约需 2-4 小时
   - GPU 训练：每个模型约需 10-30 分钟
6. **日志文件**：TensorBoard 日志文件会持续累积，建议定期清理旧日志
7. **缓存文件**：`__pycache__/` 和 `.idea/` 目录可以安全删除，但会在需要时自动重新生成
8. **TensorBoard 运行问题**：
   - **Windows PowerShell 报错**：如果直接运行 `tensorboard` 命令报错，请使用 `python -m tensorboard.main --logdir=runs`
   - **端口被占用**：如果 6006 端口被占用，使用 `--port` 参数指定其他端口
   - **无法访问**：确保防火墙没有阻止本地连接，或尝试使用 `127.0.0.1:6006` 访问




---

## 🔍 文件用途速查表

| 文件/文件夹 | 类型 | 用途 | 是否必需 |
|------------|------|------|---------|
| `model.py` | Python 脚本 | ResNet 模型定义（核心模块） | ✅ 必需 |
| `utils.py` | Python 脚本 | 公共工具函数（数据加载、评估） | ✅ 必需 |
| `train_resnet18.py` | Python 脚本 | 优化器对比实验（主实验） | ✅ 推荐 |
| `train_resnets.py` | Python 脚本 | 模型深度对比实验 | ⚪ 可选 |
| `train_lr.py` | Python 脚本 | 学习率对比实验 | ⚪ 可选 |
| `loss_b.py` | Python 脚本 | Flooding 损失函数实验 | ⚪ 可选 |
| `test_version.py` | Python 脚本 | 环境版本检查 | ⚪ 可选 |
| `data/` | 数据目录 | 存储 Fashion-MNIST 数据集（仅压缩文件） | ✅ 必需（自动生成） |
| `checkpoints/` | 模型目录 | 保存训练好的模型 | ✅ 必需（自动生成） |
| `runs/` | 日志目录 | TensorBoard 训练日志 | ✅ 必需（自动生成） |
| `__pycache__/` | 缓存目录 | Python 字节码缓存 | ⚪ 自动生成 |
| `.idea/` | IDE 配置 | PyCharm 项目配置 | ⚪ 自动生成 |

---

## 📚 相关资源

- [Fashion-MNIST 数据集](https://github.com/zalandoresearch/fashion-mnist)
- [PyTorch 官方文档](https://pytorch.org/docs/stable/index.html)
- [TensorBoard 使用指南](https://www.tensorflow.org/tensorboard)
- [ResNet 论文](https://arxiv.org/abs/1512.03385)
- [Flooding 论文](https://arxiv.org/abs/2002.08709)

---

## 📄 许可证

本项目仅用于学习和研究目的。

---

## 👥 贡献

欢迎提交 Issue 和 Pull Request！

---

## 📧 联系方式

如有问题或建议，请提交 Issue。

---

**最后更新**：2025年
