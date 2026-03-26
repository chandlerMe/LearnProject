import gymnasium as gym
import numpy as np
import sys
import io

# 解决编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 创建倒立摆环境（只用到classic-control，不用box2d）
env = gym.make('CartPole-v1', render_mode='human')
state, info = env.reset(seed=42)
print("Initial state:", state)

# 跑仿真
for step in range(50):
    env.render()
    action = env.action_space.sample()
    next_state, reward, terminated, truncated, info = env.step(action)
    print(f"Step {step+1} | Action: {action} | Cart position: {next_state[0]:.2f}")
    if terminated or truncated:
        break

env.close()
print("\n✅ 倒立摆仿真运行成功！无box2d依赖也能正常跑～")