"""
公共工具函数模块
包含数据加载、模型评估等通用函数
"""
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score
from torchvision import datasets


def get_data_loaders(batch_size=128, test_batch_size=100):
    """
    获取 Fashion-MNIST 数据加载器
    
    Args:
        batch_size: 训练批次大小
        test_batch_size: 测试批次大小
    
    Returns:
        train_loader, test_loader: 训练和测试数据加载器
    """
    # 数据增强与加载
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),  # 随机水平翻转
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # Fashion-MNIST归一化
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # Fashion-MNIST归一化
    ])
    
    # Fashion-MNIST 数据集
    train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform_train)
    test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False)
    
    return train_loader, test_loader


def evaluate_model(model, test_loader, device):
    """
    评估模型性能
    
    Args:
        model: 待评估的模型
        test_loader: 测试数据加载器
        device: 设备（CPU或GPU）
    
    Returns:
        precision, recall, accuracy, f1: 精确率、召回率、准确率、F1分数
    """
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    # 计算准确率，精确率，召回率
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro')
    recall = recall_score(all_labels, all_preds, average='macro')
    f1 = f1_score(all_labels, all_preds, average='macro')

    return precision, recall, accuracy, f1

