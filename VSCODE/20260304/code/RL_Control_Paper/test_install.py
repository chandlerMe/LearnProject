import numpy as np
import torch
import gymnasium as gym
import matplotlib.pyplot as plt
import sys
import io


sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
# 验证所有依赖
print("NumPy版本：", np.__version__)
print("PyTorch版本：", torch.__version__)
print("Gym环境：", gym.__version__)
print("\n所有依赖安装成功！可以开始写论文代码了～")