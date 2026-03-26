import numpy as np
import sys
import io
"""
核心：机器人/倒立摆的状态方程 x_dot = A*x + B*u
这是我们论文的“控制理论基础”，也是你比纯AI选手强的地方
"""
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 定义倒立摆的状态矩阵A和输入矩阵B
def get_cartpole_matrix():
    # 物理参数（论文里会写在“系统建模”部分）
    g = 9.8   # 重力加速度
    mc = 1.0  # 小车质量
    mp = 0.1  # 摆杆质量
    l = 0.5   # 摆杆长度
    total_m = mc + mp

    # 线性化后的状态矩阵A（4x4，对应4维状态）
    A = np.array([
        [0, 1, 0, 0],                      # 位置的导数 = 速度
        [0, 0, -mp*g/total_m, 0],          # 速度的导数 = 摆杆重力带来的加速度
        [0, 0, 0, 1],                      # 角度的导数 = 角速度
        [0, 0, g*(total_m)/(l*total_m), 0] # 角速度的导数 = 重力带来的角加速度
    ])

    # 输入矩阵B（4x1，对应1维控制输入）
    B = np.array([
        [0],
        [1/total_m],        # 控制输入对小车速度的影响
        [0],
        [-1/(l*total_m)]    # 控制输入对摆杆角速度的影响
    ])
    return A, B

# 计算状态导数（论文里的核心公式）
if __name__ == "__main__":
    A, B = get_cartpole_matrix()
    
    # 初始状态：摆杆有小角度（0.1弧度≈5.7度），其他状态为0
    x = np.array([[0],   # 小车位置
                  [0],   # 小车速度
                  [0.1], # 摆杆角度
                  [0]])  # 摆杆角速度
    
    # 控制输入：向右推小车（u=1）
    u = np.array([[1]])
    
    # 状态方程核心计算：x_dot = A*x + B*u（矩阵乘法）
    x_dot = A @ x + B @ u

    # 打印结果（论文里的“建模验证”部分）
    print("===== 状态空间建模结果 =====")
    print("状态矩阵A：\n", np.round(A, 3))  # 保留3位小数，更易读
    print("\n输入矩阵B：\n", np.round(B, 3))
    print("\n初始状态x：\n", x)
    print("\n控制输入u：\n", u)
    print("\n状态导数x_dot：\n", np.round(x_dot, 3))
    print("\n✅ 状态方程计算完成！这是我们论文的理论核心～")