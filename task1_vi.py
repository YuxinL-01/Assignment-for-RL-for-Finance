import matplotlib.pyplot as plt
import numpy as np
from market_env import BinomialMarketEnv


def run_value_iteration(env, eta=1e-8):
  """
    Perform synchronous Value Iteration to approximate the optimal value function v*.
    执行同步价值迭代 (Synchronous Value Iteration) 以逼近最优价值函数 v*。

    Parameters / 参数:
        env: BinomialMarketEnv instance / 二项市场环境实例
        eta: convergence tolerance (sup-norm threshold) / 收敛精度阈值 (无穷范数误差上限)
    """
  # Initialize v_0(x) = 0 for all active states x in G (terminal values stay 0)
  # 初始化所有活跃状态 x ∈ G 的价值 v_0(x) = 0（终止状态 Low/High 价值始终保持为 0）
  v = np.zeros(env.n_states, dtype=float)

  # Track v_k(x0) across sweeps k = 0, 1, 2, ... for Figure 1
  # 记录每次扫描轮数 k 下的初始财富估值 v_k(x0)，用于绘制 Figure 1
  v_x0_history = [v[env.x0_idx]]

  k = 0
  while True:
    # Compute Q_k(s, a) = R(s, a) + gamma * sum_{s'} P(s' | s, a) * v_k(s') for all (s, a)
    # 向量化计算所有状态-动作对的 Q 值：Q_k(s, a) = R(s, a) + gamma * sum_{s'} P(s' | s, a) * v_k(s')
    # Note: Infeasible actions have R_sa = -inf, so they will never be chosen by np.max
    # 注意：不可行动作的 R_sa 已设为 -inf，因此取最大值时会自动排除不可行动作
    q_sa = env.R_sa + env.gamma * np.einsum("sap,p->sa", env.P_sa, v)

    # Apply the Optimal Bellman Operator: v_{k+1}(x) = (B* v_k)(x) = max_{a in A(x)} Q_k(x, a)
    # 应用最优贝尔曼算子 B*：对每个状态取所有可行动作的最大 Q 值作为新一轮状态价值
    v_next = np.max(q_sa, axis=1)

    # Compute sup-norm difference: max_{x in G} |v_{k+1}(x) - v_k(x)|
    # 计算相邻两轮之间所有活跃状态的最大绝对误差（无穷范数）
    sup_diff = np.max(np.abs(v_next - v))

    # Update value table and record v_{k+1}(x0)
    # 更新价值表并记录第 k+1 轮的初始状态估值
    v = v_next
    k += 1
    v_x0_history.append(v[env.x0_idx])

    # Check stopping criterion / 检查收敛停止条件
    if sup_diff <= eta:
      break

  # Extract greedy deterministic policy from the converged value function v
  # 从收敛后的最终价值函数 v 中提取确定性贪婪策略 a*(x)
  final_q_sa = env.R_sa + env.gamma * np.einsum("sap,p->sa", env.P_sa, v)
  greedy_policy = np.argmax(final_q_sa, axis=1)

  return v, greedy_policy, v_x0_history, k


def plot_figure1(v_x0_history, final_v_x0, best_a_idx, best_portfolio):
  """
    Generate and save Figure 1: Convergence of v_k(x0) over sweep number k.
    生成并保存 Figure 1：初始财富估值 v_k(x0) 随扫描轮数 k 的收敛曲线。
    """
  plt.figure(figsize=(7.5, 4.5), dpi=300)
  sweeps = np.arange(len(v_x0_history))

  plt.plot(
      sweeps,
      v_x0_history,
      color="#1f77b4",
      linewidth=2.0,
      label=r"$v_k(x_0)$",
  )
  plt.axhline(
      final_v_x0,
      color="#d62728",
      linestyle="--",
      linewidth=1.2,
      label=f"Converged value = {final_v_x0:.6f}",
  )

  plt.title(r"Task 1: Value Iteration Convergence at Initial Wealth $x_0$")
  plt.xlabel(r"Sweep Number $k$")
  plt.ylabel(r"Estimated Value $v_k(x_0)$")
  plt.grid(True, linestyle=":", alpha=0.6)
  plt.legend(loc="lower right")
  plt.tight_layout()

  plt.savefig("fig1.png")
  plt.close()


if __name__ == "__main__":
  env = BinomialMarketEnv()
  eta = 1e-8

  v_vi, policy_vi, v_x0_hist, total_sweeps = run_value_iteration(env, eta=eta)

  x0_idx = env.x0_idx
  final_v_x0 = v_vi[x0_idx]
  best_a_idx = policy_vi[x0_idx]
  best_portfolio = env.D[best_a_idx]

  print("=== Task 1: Value Iteration Results ===")
  print(f"Tolerance eta: {eta:.1e}")
  print(f"Total sweeps to converge: {total_sweeps}")
  print(f"Final value v_final(x0 = {env.x0}): {final_v_x0:.8f}")
  print(f"Theoretical upper bound (1 - gamma)^(-1): {1.0 / (1.0 - env.gamma):.4f}")
  print(f"Greedy optimal portfolio index at x0: Portfolio {best_a_idx}")
  print(f"Greedy optimal portfolio vector a*(x0): {best_portfolio}")

  plot_figure1(v_x0_hist, final_v_x0, best_a_idx, best_portfolio)
  print("Saved Figure 1 to fig1.png")