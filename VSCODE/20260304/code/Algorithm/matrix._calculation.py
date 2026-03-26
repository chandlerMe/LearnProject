import numpy as np
import sys
import io

# 解决编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# ====================== 1. 计算2×2矩阵特征值（P1）======================
# 定义矩阵 P1 = [[2,1],[1,2]]
P1 = np.array([[2, 1], 
               [1, 2]])

# 计算特征值和特征向量（只取特征值即可，特征向量暂时用不上）
eigenvalues_P1, eigenvectors_P1 = np.linalg.eig(P1)

print("=== 2×2矩阵 P1 的计算结果 ===")
print(f"矩阵 P1：\n{P1}")
print(f"特征值：{eigenvalues_P1}")  # 输出 [3. 1.]
print(f"是否正定：{all(eigenvalues_P1 > 0)}")  # True


# ====================== 2. 计算2×2矩阵 P2（反面例子）======================
P2 = np.array([[1, 2], 
               [2, 1]])
eigenvalues_P2 = np.linalg.eig(P2)[0]  # 只取特征值

print("\n=== 2×2矩阵 P2 的计算结果 ===")
print(f"矩阵 P2：\n{P2}")
print(f"特征值：{eigenvalues_P2}")  # 输出 [ 3. -1.]
print(f"是否正定：{all(eigenvalues_P2 > 0)}")  # False


# ====================== 3. 计算4阶对角矩阵（论文里的李雅普诺夫P矩阵）======================
# 定义4阶对角矩阵 diag(10,5,100,10)
P_4d = np.diag([10, 5, 100, 10])  # 快速创建对角矩阵
eigenvalues_P4d = np.linalg.eig(P_4d)[0]

print("\n=== 4阶对角矩阵 P_4d 的计算结果 ===")
print(f"矩阵 P_4d：\n{P_4d}")
print(f"特征值：{eigenvalues_P4d}")  # 输出 [ 10.   5. 100.  10.]
print(f"是否正定：{all(eigenvalues_P4d > 0)}")  # True


# ====================== 4. 练习题计算（刚才的A和B矩阵）======================
# 练习题1：A = [[1,0],[0,2]]
A = np.array([[1, 0], 
              [0, 2]])
eigenvalues_A = np.linalg.eig(A)[0]

# 练习题2：B = [[3,1],[1,3]]
B = np.array([[3, 1], 
              [1, 3]])
eigenvalues_B = np.linalg.eig(B)[0]

print("\n=== 练习题答案 ===")
print(f"A矩阵特征值：{eigenvalues_A}")  # [1. 2.]
print(f"B矩阵特征值：{eigenvalues_B}")  # [4. 2.]
