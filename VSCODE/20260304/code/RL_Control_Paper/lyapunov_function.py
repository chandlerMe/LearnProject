import numpy as np

"""
核心：定义倒立摆的李雅普诺夫函数 V(x) = x^T * P * x
V(x) 是正定函数，且 V_dot(x) < 0 → 系统全局渐近稳定
这是我们论文的“理论核心”，也是吊打纯RL的关键
"""

# 1. 设计李雅普诺夫矩阵P（正定矩阵，保证V(x)正定）
def get_lyapunov_P():
    # P是4x4正定矩阵（论文里会通过Lyapunov方程 A^T P + P A = -Q 求解，这里先用经验值）
    P = np.diag([10.0, 5.0, 100.0, 10.0])  # 对角矩阵，摆杆角度权重最大（优先保证稳定）
    return P

# 2. 计算李雅普诺夫函数值 V(x)
def lyapunov_function(x, P):
    # x: 4维状态 [小车位置, 速度, 摆杆角度, 角速度]
    # 转成列向量（矩阵乘法要求）
    x = np.array(x).reshape(-1, 1)
    # V(x) = x^T * P * x （标量，正定）
    V = x.T @ P @ x
    return float(V)

# 3. 计算李雅普诺夫函数的导数 V_dot(x)（判断稳定性）
def lyapunov_derivative(x, u, A, B, P):
    # x_dot = A*x + B*u → V_dot = x_dot^T P x + x^T P x_dot
    x = np.array(x).reshape(-1, 1)
    u = np.array(u).reshape(-1, 1)
    x_dot = A @ x + B @ u
    
    V_dot = x_dot.T @ P @ x + x.T @ P @ x_dot
    return float(V_dot)

# 测试：验证李雅普诺夫函数计算
if __name__ == "__main__":
    # 加载状态矩阵A、B（复用之前的代码）
    from state_equation import get_cartpole_matrix
    A, B = get_cartpole_matrix()
    
    # 加载李雅普诺夫矩阵P
    P = get_lyapunov_P()
    
    # 测试状态1：摆杆垂直（稳定状态）
    x_stable = [0, 0, 0, 0]  # 位置0，速度0，角度0，角速度0
    V_stable = lyapunov_function(x_stable, P)
    V_dot_stable = lyapunov_derivative(x_stable, [0], A, B, P)
    print("稳定状态 - V(x):", V_stable, "V_dot(x):", V_dot_stable)
    
    # 测试状态2：摆杆倾斜（不稳定状态）
    x_unstable = [0, 0, 0.5, 0]  # 摆杆角度0.5弧度（≈28度）
    V_unstable = lyapunov_function(x_unstable, P)
    V_dot_unstable = lyapunov_derivative(x_unstable, [0], A, B, P)
    print("不稳定状态 - V(x):", V_unstable, "V_dot(x):", V_dot_unstable)
    
    # 核心判断：V_dot < 0 → 系统稳定
    print("\n核心结论：V_dot < 0 时，倒立摆稳定（我们的论文要保证这一点）")