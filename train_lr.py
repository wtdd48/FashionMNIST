"""
学习率对比实验脚本

比较 SGDM 和 Adagrad 两种优化器在不同学习率（0.1、0.01、0.001）下的性能表现。
通过控制变量法，固定模型架构（ResNet18）和训练设置，仅改变学习率，分析学习率对训练效果的影响。

实验配置：
- 模型：ResNet18
- 优化器：
  * SGDM（SGD with Momentum）：学习率 0.1、0.01、0.001，动量 0.9
  * Adagrad：学习率 0.1、0.01、0.001
- 训练轮数：100 epochs
- 批次大小：128（训练），100（测试）

输出：
- 训练日志：runs/lr/{优化器}_{学习率}/
- 不保存模型文件（仅用于性能对比）
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from model import *
from utils import get_data_loaders, evaluate_model


# 设备选择：自动检测并使用 GPU（如果可用），否则使用 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 获取数据加载器
train_loader, test_loader = get_data_loaders(batch_size=128, test_batch_size=100)

# 定义损失函数
criterion = nn.CrossEntropyLoss()


model_SGDM_01 = ResNet18().to(device)
model_SGDM_001 = ResNet18().to(device)
model_SGDM_0001 = ResNet18().to(device)

model_Adagrad_01 = ResNet18().to(device)
model_Adagrad_001= ResNet18().to(device)
model_Adagrad_0001 = ResNet18().to(device)

models = [model_SGDM_01, model_SGDM_001, model_SGDM_0001, model_Adagrad_01, model_Adagrad_001, model_Adagrad_0001]

# 定义优化器
optimizers = {
    'SGDM_01': optim.SGD(model_SGDM_01.parameters(), lr=0.1, momentum=0.9),
    'SGDM_001': optim.SGD(model_SGDM_001.parameters(), lr=0.01, momentum=0.9),
    'SGDM_0001': optim.SGD(model_SGDM_0001.parameters(), lr=0.001, momentum=0.9),

    'Adagrad_01': optim.Adagrad(model_Adagrad_01.parameters(), lr=0.1),
    'Adagrad_001': optim.Adagrad(model_Adagrad_001.parameters(), lr=0.01),
    'Adagrad_0001': optim.Adagrad(model_Adagrad_0001.parameters(), lr=0.001)
}

# TensorBoard的记录器
writers = [
    SummaryWriter('./runs/lr/SGDM_01'),
    SummaryWriter('./runs/lr/SGDM_001'),
    SummaryWriter('./runs/lr/SGDM_0001'),
    SummaryWriter('./runs/lr/Adagrad_01'),
    SummaryWriter('./runs/lr/Adagrad_001'),
    SummaryWriter('./runs/lr/Adagrad_0001')
]



def train_model(optimizer, model, train_loader, test_loader, criterion, idx, epochs):
    """
    训练模型
    
    执行完整的训练流程，包括前向传播、损失计算、反向传播和参数更新。
    每个 epoch 结束后评估模型性能，并将指标记录到 TensorBoard。
    注意：本脚本仅记录测试集指标（不记录训练集指标）。
    
    Args:
        optimizer: 优化器实例（SGDM 或 Adagrad，使用不同学习率）
        model: 待训练的模型
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        criterion: 损失函数（CrossEntropyLoss）
        idx (int): 模型索引（用于选择对应的 TensorBoard writer 和标签）
        epochs (int): 训练轮数
    
    Returns:
        model: 训练完成的模型
    """
    for epoch in range(epochs):
        model.train()
        epoch = epoch + 1
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            # 前向传播
            outputs = model(inputs)

            # 计算损失
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # 每个epoch记录一次平均损失
        avg_loss_train = running_loss / len(train_loader)

        running_loss = 0.0
        model.eval()
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
        avg_loss_test = running_loss / len(test_loader)

        # 记录测试集上的损失、准确率、精确率、召回率到 TensorBoard
        precision, recall, accuracy, f1 = evaluate_model(model, test_loader, device)
        writer = writers[idx - 1]
        # 根据优化器类型选择标签
        tag = 'SGDM' if idx <= 3 else 'Adagrad'
        writer.add_scalar(f'Loss/{tag}', avg_loss_test, epoch)
        writer.add_scalar(f'Accuracy/{tag}', accuracy, epoch)
        writer.add_scalar(f'Precision/{tag}', precision, epoch)
        writer.add_scalar(f'Recall/{tag}', recall, epoch)
        writer.add_scalar(f'F1/{tag}', f1, epoch)

        print('epoch:', epoch , '---Loss: ', avg_loss_train, '---Accuracy:', accuracy)

    return model


# ==================== 主训练流程 ====================
# 依次使用不同学习率训练模型（SGDM 和 Adagrad 各 3 种学习率）
for idx, (opt_name, optimizer) in enumerate(optimizers.items()):
    print(f"Training with {opt_name} optimizer...")
    model = models[idx]  # 为每个配置使用独立的模型实例
    # 训练模型
    trained_model = train_model(optimizer, model, train_loader, test_loader, criterion, idx=idx+1, epochs=100)


# 关闭 TensorBoard
for writer in writers:
    writer.close()
