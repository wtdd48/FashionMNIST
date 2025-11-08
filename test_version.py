"""
环境版本检查脚本
用于检查项目所需的依赖库版本和系统环境
"""

import sys
import platform

def check_python_version():
    """检查 Python 版本"""
    print("=" * 60)
    print("Python 环境信息")
    print("=" * 60)
    print(f"Python 版本: {sys.version}")
    print(f"Python 路径: {sys.executable}")
    print(f"平台信息: {platform.platform()}")
    print(f"系统架构: {platform.machine()}")
    print()

def check_torch():
    """检查 PyTorch 相关库"""
    print("=" * 60)
    print("PyTorch 相关库")
    print("=" * 60)
    try:
        import torch
        print(f"[OK] PyTorch 版本: {torch.__version__}")
        print(f"  CUDA 可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA 版本: {torch.version.cuda}")
            print(f"  GPU 数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("  (使用 CPU 模式)")
    except ImportError:
        print("[X] PyTorch 未安装")
        print("  请运行: pip install torch")
    print()

def check_torchvision():
    """检查 torchvision"""
    print("=" * 60)
    print("torchvision 库")
    print("=" * 60)
    try:
        import torchvision
        print(f"[OK] torchvision 版本: {torchvision.__version__}")
    except ImportError:
        print("[X] torchvision 未安装")
        print("  请运行: pip install torchvision")
    print()

def check_sklearn():
    """检查 scikit-learn"""
    print("=" * 60)
    print("scikit-learn 库")
    print("=" * 60)
    try:
        import sklearn
        print(f"[OK] scikit-learn 版本: {sklearn.__version__}")
    except ImportError:
        print("[X] scikit-learn 未安装")
        print("  请运行: pip install scikit-learn")
    print()

def check_tensorboard():
    """检查 tensorboard"""
    print("=" * 60)
    print("TensorBoard 库")
    print("=" * 60)
    try:
        import tensorboard
        print(f"[OK] tensorboard 版本: {tensorboard.__version__}")
    except ImportError:
        print("[X] tensorboard 未安装")
        print("  请运行: pip install tensorboard")
    print()

def check_numpy():
    """检查 numpy"""
    print("=" * 60)
    print("NumPy 库")
    print("=" * 60)
    try:
        import numpy as np
        print(f"[OK] NumPy 版本: {np.__version__}")
    except ImportError:
        print("[X] NumPy 未安装")
        print("  请运行: pip install numpy")
    print()

def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("Fashion-MNIST 优化器对比项目 - 环境检查")
    print("=" * 60)
    print()
    
    check_python_version()
    check_torch()
    check_torchvision()
    check_sklearn()
    check_tensorboard()
    check_numpy()
    
    print("=" * 60)
    print("环境检查完成！")
    print("=" * 60)
    print()
    print("如果所有依赖库都已正确安装，可以运行训练脚本：")
    print("  python train_resnet18.py")
    print()

if __name__ == "__main__":
    main()

