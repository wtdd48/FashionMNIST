"""
ResNet 模型定义模块
实现了 ResNet 架构，包含 BasicBlock 和 Bottleneck 两种残差块
支持 ResNet18、ResNet34、ResNet50、ResNet101、ResNet152 等多种深度
已适配 Fashion-MNIST 数据集（1通道输入，28×28图像尺寸）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """
    ResNet 基础残差块（BasicBlock）
    
    用于 ResNet18 和 ResNet34 等浅层网络，包含两个 3×3 卷积层。
    通过残差连接（shortcut）实现恒等映射，有助于解决深度网络的梯度消失问题。
    
    Attributes:
        expansion (int): 通道扩展系数，BasicBlock 为 1（不扩展通道数）
        conv1 (nn.Conv2d): 第一个 3×3 卷积层
        bn1 (nn.BatchNorm2d): 第一个批归一化层
        conv2 (nn.Conv2d): 第二个 3×3 卷积层
        bn2 (nn.BatchNorm2d): 第二个批归一化层
        shortcut (nn.Sequential): 残差连接路径，当需要调整维度时包含 1×1 卷积
    """
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        """
        初始化 BasicBlock
        
        Args:
            in_planes (int): 输入通道数
            planes (int): 输出通道数（也是中间层通道数）
            stride (int): 第一个卷积层的步长，默认为 1
                        当 stride > 1 时，会进行下采样
        """
        super(BasicBlock, self).__init__()
        # 第一个卷积层：可能进行下采样（stride > 1）
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        # 第二个卷积层：保持特征图尺寸不变（stride = 1）
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        # 残差连接：如果输入输出维度不匹配，需要添加 1×1 卷积调整
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量，形状为 (batch_size, in_planes, H, W)
        
        Returns:
            torch.Tensor: 输出张量，形状为 (batch_size, planes*expansion, H', W')
                        其中 H', W' 可能因 stride 而减小
        """
        # 第一个卷积块：Conv -> BN -> ReLU
        out = F.relu(self.bn1(self.conv1(x)))
        # 第二个卷积块：Conv -> BN（不激活）
        out = self.bn2(self.conv2(out))
        # 残差连接：将输入直接加到输出上
        out += self.shortcut(x)
        # 最后激活
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    """
    ResNet 瓶颈残差块（Bottleneck）
    
    用于 ResNet50、ResNet101、ResNet152 等深层网络。
    采用 1×1 -> 3×3 -> 1×1 的瓶颈结构，先降维再升维，减少计算量。
    
    Attributes:
        expansion (int): 通道扩展系数，Bottleneck 为 4（输出通道数是中间层的4倍）
        conv1 (nn.Conv2d): 第一个 1×1 卷积层（降维）
        bn1 (nn.BatchNorm2d): 第一个批归一化层
        conv2 (nn.Conv2d): 第二个 3×3 卷积层（主要特征提取）
        bn2 (nn.BatchNorm2d): 第二个批归一化层
        conv3 (nn.Conv2d): 第三个 1×1 卷积层（升维）
        bn3 (nn.BatchNorm2d): 第三个批归一化层
        shortcut (nn.Sequential): 残差连接路径
    """
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        """
        初始化 Bottleneck
        
        Args:
            in_planes (int): 输入通道数
            planes (int): 中间层通道数（输出通道数为 planes * expansion = 4 * planes）
            stride (int): 第二个卷积层的步长，默认为 1
        """
        super(Bottleneck, self).__init__()
        # 1×1 卷积：降维，减少参数量
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        # 3×3 卷积：主要特征提取，可能进行下采样
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        # 1×1 卷积：升维，扩展通道数到 4 倍
        self.conv3 = nn.Conv2d(planes, self.expansion *
                               planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)

        # 残差连接
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量
        
        Returns:
            torch.Tensor: 输出张量，通道数为输入 planes 的 4 倍
        """
        # 1×1 卷积降维并激活
        out = F.relu(self.bn1(self.conv1(x)))
        # 3×3 卷积提取特征并激活
        out = F.relu(self.bn2(self.conv2(out)))
        # 1×1 卷积升维（不激活）
        out = self.bn3(self.conv3(out))
        # 残差连接
        out += self.shortcut(x)
        # 最后激活
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    """
    ResNet 主网络类
    
    实现了完整的 ResNet 架构，包含初始卷积层、四个残差层和分类层。
    支持使用 BasicBlock 或 Bottleneck 构建不同深度的网络。
    
    Attributes:
        in_planes (int): 当前特征图的通道数
        conv1 (nn.Conv2d): 初始 3×3 卷积层
        bn1 (nn.BatchNorm2d): 初始批归一化层
        layer1-4 (nn.Sequential): 四个残差层，每层包含多个残差块
        linear (nn.Linear): 最终的分类层
    """
    
    def __init__(self, block, num_blocks, num_classes=10):
        """
        初始化 ResNet 网络
        
        Args:
            block: 残差块类型（BasicBlock 或 Bottleneck）
            num_blocks (list): 四个残差层中每层包含的残差块数量
                             例如 [2, 2, 2, 2] 表示每层 2 个块（ResNet18）
            num_classes (int): 分类类别数，Fashion-MNIST 为 10 类，默认为 10
        """
        super(ResNet, self).__init__()
        self.in_planes = 64

        # 初始卷积层：将输入从 1 通道扩展到 64 通道
        # 注意：Fashion-MNIST 是灰度图，输入通道数为 1（而不是 RGB 的 3）
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        # 构建四个残差层
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        # 分类层：将特征图映射到类别数
        self.linear = nn.Linear(512*block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        """
        构建一个残差层
        
        Args:
            block: 残差块类型（BasicBlock 或 Bottleneck）
            planes (int): 该层的通道数
            num_blocks (int): 该层包含的残差块数量
            stride (int): 第一个残差块的步长
        
        Returns:
            nn.Sequential: 包含多个残差块的序列模块
        """
        # 第一个块使用指定的 stride（可能进行下采样）
        # 后续块使用 stride=1（保持尺寸不变）
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            # 更新通道数：BasicBlock 不扩展，Bottleneck 扩展 4 倍
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入图像，形状为 (batch_size, 1, 28, 28)
        
        Returns:
            torch.Tensor: 分类 logits，形状为 (batch_size, num_classes)
        """
        # 初始卷积和激活
        out = F.relu(self.bn1(self.conv1(x)))
        # 通过四个残差层
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        # 全局平均池化：将特征图尺寸变为 1×1，适配不同输入尺寸
        # 对于 28×28 输入，经过下采样后变为 4×4，池化后变为 1×1
        out = F.adaptive_avg_pool2d(out, (1, 1))
        # 展平为向量
        out = out.view(out.size(0), -1)
        # 分类
        out = self.linear(out)
        return out


def ResNet18():
    """
    构建 ResNet18 模型
    
    使用 BasicBlock，四个残差层的块数分别为 [2, 2, 2, 2]
    总层数：1（初始卷积）+ 2×4（4个残差层，每层2个块）+ 1（分类层） = 18 层
    
    Returns:
        ResNet: ResNet18 模型实例
    """
    return ResNet(BasicBlock, [2, 2, 2, 2])


def ResNet34():
    """
    构建 ResNet34 模型
    
    使用 BasicBlock，四个残差层的块数分别为 [3, 4, 6, 3]
    总层数：1 + (3+4+6+3)×2 + 1 = 34 层
    
    Returns:
        ResNet: ResNet34 模型实例
    """
    return ResNet(BasicBlock, [3, 4, 6, 3])


def ResNet50():
    """
    构建 ResNet50 模型
    
    使用 Bottleneck，四个残差层的块数分别为 [3, 4, 6, 3]
    总层数：1 + (3+4+6+3)×3 + 1 = 50 层
    
    Returns:
        ResNet: ResNet50 模型实例
    """
    return ResNet(Bottleneck, [3, 4, 6, 3])


def ResNet101():
    """
    构建 ResNet101 模型
    
    使用 Bottleneck，四个残差层的块数分别为 [3, 4, 23, 3]
    总层数：1 + (3+4+23+3)×3 + 1 = 101 层
    
    Returns:
        ResNet: ResNet101 模型实例
    """
    return ResNet(Bottleneck, [3, 4, 23, 3])


def ResNet152():
    """
    构建 ResNet152 模型
    
    使用 Bottleneck，四个残差层的块数分别为 [3, 8, 36, 3]
    总层数：1 + (3+8+36+3)×3 + 1 = 152 层
    
    Returns:
        ResNet: ResNet152 模型实例
    """
    return ResNet(Bottleneck, [3, 8, 36, 3])

