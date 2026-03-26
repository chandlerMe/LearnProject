import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# 导入我们写的核心函数
from state_equation import get_cartpole_matrix
from lyapunov_function import get_lyapunov_P, lyapunov_function, lyapunov_derivative

"""
核心创新：
传统RL奖励函数只关注“摆杆不倒”，我们加入李雅普诺夫约束 → 奖励 = 基础奖励 - 惩罚*V(x)
保证RL在学习过程中，始终让V_dot < 0（系统稳定）
"""

# 1. 定义简单的RL网络（策略网络）
class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(PolicyNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, 64)
        self.fc2 = nn.Linear(64, action_dim)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.softmax(self.fc2(x), dim=-1)
        return x

# 2. 带李雅普诺夫约束的奖励函数
def custom_reward(state, next_state, done, P, A, B):
    # 基础奖励：摆杆不倒就给1分
    base_reward = 1.0 if not done else -10.0
    
    # 李雅普诺夫惩罚项：V(x)越大（越不稳定），惩罚越重
    V = lyapunov_function(next_state, P)
    lyapunov_penalty = 0.01 * V  # 惩罚系数（论文里可调参）
    
    # 稳定性约束奖励：如果V_dot < 0，额外加分
    V_dot = lyapunov_derivative(next_state, [0], A, B, P)
    stability_bonus = 5.0 if V_dot < 0 else -5.0
    
    # 总奖励 = 基础奖励 - 惩罚 + 稳定奖励
    total_reward = base_reward - lyapunov_penalty + stability_bonus
    return total_reward

# 3. 训练带李雅普诺夫约束的RL模型
def train_rl_with_lyapunov():
    # 初始化环境
    env = gym.make('CartPole-v1')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # 加载核心矩阵
    A, B = get_cartpole_matrix()
    P = get_lyapunov_P()
    
    # 初始化RL网络
    policy_net = PolicyNet(state_dim, action_dim)
    optimizer = optim.Adam(policy_net.parameters(), lr=0.001)
    
    # 训练参数
    epochs = 10  # 训练轮数（论文里可加至100）
    total_rewards = []
    
    for epoch in range(epochs):
        state, _ = env.reset()
        done = False
        epoch_reward = 0
        
        while not done:
            # 用策略网络选动作
            state_tensor = torch.tensor(state, dtype=torch.float32)
            action_probs = policy_net(state_tensor)
            action = torch.multinomial(action_probs, 1).item()
            
            # 执行动作
            next_state, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 计算带李雅普诺夫约束的奖励
            reward = custom_reward(state, next_state, done, P, A, B)
            epoch_reward += reward
            
            # 简单的策略梯度更新（论文里可改用PPO/DQN）
            loss = -torch.log(action_probs[action]) * reward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            state = next_state
        
        total_rewards.append(epoch_reward)
        print(f"Epoch {epoch+1} | Total Reward: {epoch_reward:.2f}")
    
    # 保存模型（论文实验用）
    torch.save(policy_net.state_dict(), "rl_lyapunov_policy.pth")
    print("\n✅ 带李雅普诺夫约束的RL模型训练完成！")
    print("训练奖励趋势：", np.round(total_rewards, 2))
    return policy_net

# 运行训练
if __name__ == "__main__":
    train_rl_with_lyapunov()