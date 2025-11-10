"""
Flooding 损失函数实验脚本

测试 Flooding 正则化技术中不同参数 b 对模型训练效果的影响。
Flooding 是一种防止模型过度拟合到训练集的技术，通过将损失函数"淹没"在某个水平 b 之上来防止训练损失过低。

Flooding 损失公式：L_flood = |L - b| + b
- 当 L > b 时，L_flood = L（正常训练）
- 当 L < b 时，L_flood = 2b - L（反向梯度，防止过拟合）

实验配置：
- 模型：ResNet18
- 优化器：Adagrad（学习率 0.01）
- Flooding 参数 b：0.01、0.03、0.06、0.1
- 训练轮数：100 epochs
- 批次大小：128（训练），100（测试）

输出：
- 训练日志：runs/loss_b/b_{参数值}/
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

b_01 = ResNet18().to(device)
b_03 = ResNet18().to(device)
b_06 = ResNet18().to(device)
b_10 = ResNet18().to(device)

models = [b_01, b_03, b_06, b_10]
b_list = [0.01, 0.03, 0.06, 0.1]
# 定义优化器
optimizers = {
    'b_01': optim.Adagrad(b_01.parameters(), lr=0.01),
    'b_03': optim.Adagrad(b_03.parameters(), lr=0.01),
    'b_06': optim.Adagrad(b_06.parameters(), lr=0.01),
    'b_10': optim.Adagrad(b_10.parameters(), lr=0.01)
}

# TensorBoard的记录器
writers = [
    SummaryWriter('./runs/loss_b/b_01'),
    SummaryWriter('./runs/loss_b/b_03'),
    SummaryWriter('./runs/loss_b/b_06'),
    SummaryWriter('./runs/loss_b/b_10')
]


def train_model(optimizer, model, train_loader, test_loader, criterion, idx, epochs, b):
    """
    使用 Flooding 损失函数训练模型
    
    执行完整的训练流程，使用 Flooding 损失函数防止模型过拟合。
    Flooding 通过在损失函数中添加阈值 b，当损失低于 b 时反转梯度方向。
    
    Args:
        optimizer: 优化器实例（Adagrad）
        model: 待训练的模型
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        criterion: 基础损失函数（CrossEntropyLoss）
        idx (int): 模型索引（用于选择对应的 TensorBoard writer）
        epochs (int): 训练轮数
        b (float): Flooding 参数，控制损失函数的阈值
    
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

            # 计算基础损失
            loss = criterion(outputs, labels)
            # 应用 Flooding：当损失 < b 时，梯度反转，防止过拟合
            # 公式：L_flood = |L - b| + b
            flood = (loss - b).abs() + b
            flood.backward()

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
# 依次使用不同的 Flooding 参数 b 训练模型
for idx, (opt_name, optimizer) in enumerate(optimizers.items()):
    print(f"Training with {opt_name} (b={b_list[idx]})...")
    model = models[idx]  # 为每个参数配置使用独立的模型实例
    b_number = b_list[idx]  # 获取对应的 Flooding 参数
    # 训练模型
    trained_model = train_model(optimizer, model, train_loader, test_loader, criterion, idx=idx+1, epochs=100, b=b_number)


# 关闭 TensorBoard
for writer in writers:
    writer.close()