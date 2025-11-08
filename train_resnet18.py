"""
ResNet18 优化器对比实验脚本

比较 5 种不同的优化器（SGD、SGDM、Adagrad、RMSProp、Adam）在 ResNet18 模型上的性能表现。
每种优化器使用相同的 ResNet18 架构和训练设置，但采用不同的优化算法。

实验配置：
- 模型：ResNet18
- 训练轮数：100 epochs
- 批次大小：128（训练），100（测试）
- 优化器配置：
  * SGD: 学习率 0.001，无动量
  * SGDM: 学习率 0.001，动量 0.9
  * Adagrad: 学习率 0.01
  * RMSProp: 学习率 0.01
  * Adam: 学习率 0.001

输出：
- 训练日志：runs/resnet18_up/{优化器名称}/
- 模型文件：checkpoints/trained_resnet18_{优化器名称}.pth
"""

import torch
import torch.nn as nn
import torch.optim as optim
import os
from torch.utils.tensorboard import SummaryWriter
from model import *
from utils import get_data_loaders, evaluate_model


# 设备选择：自动检测并使用 GPU（如果可用），否则使用 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 创建 checkpoints 目录（如果不存在）
os.makedirs('./checkpoints', exist_ok=True)

# 获取数据加载器
train_loader, test_loader = get_data_loaders(batch_size=128, test_batch_size=100)

# 定义损失函数
criterion = nn.CrossEntropyLoss()

model_SGD = ResNet18().to(device)
model_SGDM = ResNet18().to(device)
model_Adagrad = ResNet18().to(device)
model_RMSProp = ResNet18().to(device)
model_Adam = ResNet18().to(device)

models = [model_SGD, model_SGDM, model_Adagrad, model_RMSProp, model_Adam]

# 定义优化器
optimizers = {
    'SGD': optim.SGD(model_SGD.parameters(), lr=0.001, momentum=0),
    'SGDM': optim.SGD(model_SGDM.parameters(), lr=0.001, momentum=0.9),
    'Adagrad': optim.Adagrad(model_Adagrad.parameters(), lr=0.01),
    'RMSProp': optim.RMSprop(model_RMSProp.parameters(), lr=0.01),
    'Adam': optim.Adam(model_Adam.parameters(), lr=0.001),
}

# TensorBoard的记录器
writers = [
    SummaryWriter('./runs/resnet18_up/SGD'),
    SummaryWriter('./runs/resnet18_up/SGDM'),
    SummaryWriter('./runs/resnet18_up/Adagrad'),
    SummaryWriter('./runs/resnet18_up/RMSprop'),
    SummaryWriter('./runs/resnet18_up/Adam')
]

def train_model(optimizer, model, train_loader, test_loader, criterion, idx, epochs):
    """
    训练模型
    
    执行完整的训练流程，包括前向传播、损失计算、反向传播和参数更新。
    每个 epoch 结束后评估模型性能，并将指标记录到 TensorBoard。
    
    Args:
        optimizer: 优化器实例（SGD、Adam 等）
        model: 待训练的模型
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        criterion: 损失函数（CrossEntropyLoss）
        idx (int): 模型索引（用于选择对应的 TensorBoard writer）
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

        # 记录训练集上的损失、准确率、精确率、召回率到 TensorBoard
        precision, recall, accuracy, f1 = evaluate_model(model, train_loader, device)
        writer = writers[idx - 1]
        writer.add_scalar('Loss/train', avg_loss_train, epoch)
        writer.add_scalar('Accuracy/train', accuracy, epoch)
        writer.add_scalar('Precision/train', precision, epoch)
        writer.add_scalar('Recall/train', recall, epoch)
        writer.add_scalar('F1/train', f1, epoch)

        # 记录测试集上的损失、准确率、精确率、召回率到 TensorBoard
        precision, recall, accuracy, f1 = evaluate_model(model, test_loader, device)
        writer.add_scalar('Loss/test', avg_loss_test, epoch)
        writer.add_scalar('Accuracy/test', accuracy, epoch)
        writer.add_scalar('Precision/test', precision, epoch)
        writer.add_scalar('Recall/test', recall, epoch)
        writer.add_scalar('F1/test', f1, epoch)

        print('epoch:', epoch , '---Loss: ', avg_loss_train, '---Accuracy:', accuracy)

    return model


# ==================== 主训练流程 ====================
# 依次使用 5 种不同的优化器训练 ResNet18 模型
for idx, (opt_name, optimizer) in enumerate(optimizers.items()):
    print(f"Training with {opt_name} optimizer...")
    model = models[idx]  # 为每个优化器使用独立的模型实例
    # 训练模型
    trained_model = train_model(optimizer, model, train_loader, test_loader, criterion, idx=idx+1, epochs=100)
    
    # 保存训练好的模型权重
    model_path = f"./checkpoints/trained_resnet18_{opt_name}.pth"
    torch.save(trained_model.state_dict(), model_path)
    print(f"Model trained with {opt_name} saved to {model_path}!")

# 关闭 TensorBoard
for writer in writers:
    writer.close()