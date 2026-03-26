import numpy as np
from scipy.linalg import solve_lyapunov
import sys
import io

# 解决编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 1. 倒立摆线性化A/B矩阵
A = np.array([
    [0, 1, 0, 0],
    [0, 0, -0.1*9.8/(1+0.1), 0],
    [0, 0, 0, 1],
    [0, 0, 9.8*(1+0.1)/(0.5*(1+0.1/3)), 0]
])
B = np.array([
    [0],
    [1/(1+0.1)],
    [0],
    [-1/(0.5*(1+0.1/3))]
])

# 2. 定义正定Q矩阵
Q = np.diag([1, 1, 100, 10])

# 3. 解李雅普诺夫方程 A^T P + P A = -Q
P = solve_lyapunov(A.T, Q)  # 注意参数是A.T，不是A

# 4. 验证P是否正定（核心！）
eig_P = np.linalg.eigvals(P)
is_P_positive_definite = all(eig_P > 0)

# 5. 构造V(x)函数
def lyapunov_V(x, P):
    """
    计算李雅普诺夫函数值
    x: 状态向量，shape=(4,)
    P: 李雅普诺夫矩阵，shape=(4,4)
    return: V(x) 标量
    """
    x = x.reshape(-1, 1)  # 转成4×1向量
    V = x.T @ P @ x
    return V.item()  # 转标量

# 测试：给一个状态x，计算V(x)
x_test = np.array([0.1, 0.05, 0.2, 0.1])  # 小车位置0.1m，摆杆角度0.2rad
V_test = lyapunov_V(x_test, P)

# 输出结果
print("=== 李雅普诺夫函数构造结果 ===")
print(f"A矩阵：\n{A}")
print(f"\nQ矩阵：\n{Q}")
print(f"\n解出的P矩阵：\n{P}")
print(f"\nP的特征值：{eig_P}")
print(f"P是否正定：{is_P_positive_definite}")
print(f"\n测试状态x={x_test}的V(x)值：{V_test:.4f}")