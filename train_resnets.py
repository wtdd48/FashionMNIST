"""
不同深度 ResNet 模型对比实验脚本

比较不同深度的 ResNet 模型（ResNet18、34、50、101、152）在相同训练设置下的性能表现。
所有模型使用相同的优化器（Adagrad）和学习率（0.01），以便公平对比网络深度对性能的影响。

实验配置：
- 模型：ResNet18、ResNet34、ResNet50、ResNet101、ResNet152
- 优化器：Adagrad（学习率 0.01）
- 训练轮数：100 epochs
- 批次大小：128（训练），100（测试）

输出：
- 训练日志：runs/models/{模型名称}/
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

resnet18 = ResNet18().to(device)
resnet34 = ResNet34().to(device)
resnet50 = ResNet50().to(device)
resnet101 = ResNet101().to(device)
resnet152 = ResNet152().to(device)

models = [resnet18, resnet34, resnet50, resnet101, resnet152]

# 定义优化器
optimizers = {
    'Adagrad_resnet18': optim.Adagrad(resnet18.parameters(), lr=0.01),
    'Adagrad_resnet34': optim.Adagrad(resnet34.parameters(), lr=0.01),
    'Adagrad_resnet50': optim.Adagrad(resnet50.parameters(), lr=0.01),
    'Adagrad_resnet101': optim.Adagrad(resnet101.parameters(), lr=0.01),
    'Adagrad_resnet152': optim.Adagrad(resnet152.parameters(), lr=0.01),

}

# TensorBoard的记录器
writers = [
    SummaryWriter('runs/models/resnet18'),
    SummaryWriter('runs/models/resnet34'),
    SummaryWriter('runs/models/resnet50'),
    SummaryWriter('runs/models/resnet101'),
    SummaryWriter('runs/models/resnet152')
]

def train_model(optimizer, model, train_loader, test_loader, criterion, idx, epochs):
    """
    训练模型
    
    执行完整的训练流程，包括前向传播、损失计算、反向传播和参数更新。
    每个 epoch 结束后评估模型性能，并将指标记录到 TensorBoard。
    
    Args:
        optimizer: 优化器实例（Adagrad）
        model: 待训练的模型（不同深度的 ResNet）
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
# 依次训练不同深度的 ResNet 模型
for idx, (opt_name, optimizer) in enumerate(optimizers.items()):
    print(f"Training {opt_name}...")
    model = models[idx]  # 获取对应深度的模型
    # 训练模型（使用相同的 Adagrad 优化器）
    trained_model = train_model(optimizer, model, train_loader, test_loader, criterion, idx=idx+1, epochs=100)


# 关闭 TensorBoard
for writer in writers:
    writer.close()

