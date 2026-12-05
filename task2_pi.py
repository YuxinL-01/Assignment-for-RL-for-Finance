import matplotlib.pyplot as plt
import numpy as np
from market_env import BinomialMarketEnv


def compute_vi_reference(env, eta=1e-8, max_sweeps=10000):
  """
    Helper function to run Value Iteration for cross-checking against Policy Iteration.
    辅助函数：运行价值迭代以与策略迭代结果进行数值一致性验证
    """
  v = np.zeros(env.n_states, dtype=float)
  for _ in range(max_sweeps):
    q_values = env.R_sa + env.gamma * (env.P_sa @ v)
    v_next = np.max(q_values, axis=1)
    if np.max(np.abs(v_next - v)) <= eta:
      v = v_next
      break
    v = v_next
  final_q = env.R_sa + env.gamma * (env.P_sa @ v)
  pi_vi = np.argmax(final_q, axis=1)
  return v, pi_vi


def evaluate_deterministic_policy(env, policy):
  """
    Exact Policy Evaluation for a deterministic policy pi by solving:
        (I - gamma * P_pi) * V_pi = R_pi
    对确定性策略 pi 进行精确策略评估，直接求解线性方程组 V_pi = (I - gamma * P_pi)^(-1) R_pi
    """
  state_indices = np.arange(env.n_states)
  r_pi = env.R_sa[state_indices, policy]
  p_pi = env.P_sa[state_indices, policy, :]

  eye = np.eye(env.n_states, dtype=float)
  v_pi = np.linalg.solve(eye - env.gamma * p_pi, r_pi)
  return v_pi


def run_policy_iteration(env, max_rounds=1000):
  """
    Policy Iteration with exact policy evaluation and strict tie-breaking rule:
    'Keep the current portfolio in a tie.'
    策略迭代算法（精确评估 + 严格平局保留原策略规则）
    """
  # Initialize feasible deterministic policy pi_0: conservative portfolio 0 for all states
  # 初始化可行的确定性策略 pi_0：所有状态初始均选择最保守的组合 0
  policy = np.zeros(env.n_states, dtype=int)

  policy_history = [policy.copy()]
  v_history = []
  v_x0_history = []

  for j in range(max_rounds):
    # Step 1: Policy Evaluation (compute exact v_{pi_j})
    # 第一步：策略评估，计算当前策略 pi_j 的精确状态价值函数 v_{pi_j}
    v_pi = evaluate_deterministic_policy(env, policy)
    v_history.append(v_pi.copy())
    v_x0_history.append(v_pi[env.x0_idx])

    # Step 2: Policy Improvement (greedy update with tie-breaking)
    # 第二步：策略改进，计算所有状态-动作对的动作价值 q_{pi_j}(x, a)
    q_pi = env.R_sa + env.gamma * (env.P_sa @ v_pi)

    new_policy = policy.copy()
    policy_stable = True

    for s_idx in range(env.n_states):
      current_a = policy[s_idx]
      current_q = q_pi[s_idx, current_a]
      max_q = np.max(q_pi[s_idx])

      # Tie-breaking rule: keep current portfolio if it already achieves the maximum
      # 平局打破规则：如果当前组合已经达到最大值（考虑浮点误差 1e-12），则保持原组合不变
      if max_q > current_q + 1e-12:
        best_a = int(np.argmax(q_pi[s_idx]))
        new_policy[s_idx] = best_a
        policy_stable = False

    # Stop when policy is unchanged: pi_{j+1} == pi_j
    # 当整张策略表不再变化时停止迭代
    if policy_stable:
      break

    policy = new_policy
    policy_history.append(policy.copy())

  return policy, v_history[-1], policy_history, v_history, v_x0_history


def plot_figure_2(env, v_x0_history, save_path="fig2.png"):
  """
    Generate Figure 2: Plot v_{pi_j}(x_0) against policy round j.
    生成报告所需的 Figure 2：初始财富 x_0 的策略价值随迭代轮次 j 的变化图
    """
  rounds = np.arange(len(v_x0_history))

  plt.figure(figsize=(7.5, 4.5), dpi=300)
  plt.plot(
      rounds,
      v_x0_history,
      marker="o",
      markersize=7,
      color="#2ca02c",
      linewidth=2.2,
      label=r"$v_{\pi_j}(x_0)$ (Policy Iteration)",
  )

  for j, val in enumerate(v_x0_history):
    plt.annotate(
        f"{val:.4f}",
        (j, val),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=9.5,
    )

  plt.title(
      f"Task 2: Policy Iteration Value at Initial Wealth $x_0 = {env.x0:.0f}$",
      fontsize=12,
      pad=12,
  )
  plt.xlabel("Policy Round $j$", fontsize=11)
  plt.ylabel(r"Policy Value $v_{\pi_j}(x_0)$", fontsize=11)
  plt.xticks(rounds)
  plt.ylim(min(v_x0_history) - 0.8, max(v_x0_history) + 1.0)
  plt.grid(True, linestyle=":", alpha=0.6)
  plt.legend(loc="lower right", frameon=True, fontsize=10)
  plt.tight_layout()
  plt.savefig(save_path)
  plt.close()
  print(f"Saved Figure 2 to {save_path}")


if __name__ == "__main__":
  env = BinomialMarketEnv()
  ETA = 1e-8

  # Run Policy Iteration (Task 2)
  pi_star, v_star, pi_hist, v_hist, v_x0_hist = run_policy_iteration(env)

  # Cross-check against Value Iteration (Task 1)
  v_vi, pi_vi = compute_vi_reference(env, eta=ETA)

  max_val_diff = np.max(np.abs(v_star - v_vi))
  differing_states = np.where(pi_star != pi_vi)[0]

  print("=== Task 2: Policy Iteration Results ===")
  print(
      f"Total policy rounds evaluated: {len(v_hist)} (j = 0 to {len(v_hist)-1})"
  )
  print(f"Converged benchmark v*(x0):    {v_star[env.x0_idx]:.8f}")
  print(f"Task 1 VI value v_final(x0):   {v_vi[env.x0_idx]:.8f}")
  print(
      f"Max |v_PI - v_VI| across G:    {max_val_diff:.3e} (within eta = {ETA:.1e})"
  )
  print(
      f"Number of states with differing optimal portfolio due to ties: {len(differing_states)}"
  )

  # Print Table 1 data: selected wealth levels across policy rounds j
  print(
      "\n=== Table 1 Data: Portfolios at Selected Wealth Levels Across Rounds ==="
  )
  selected_wealths = [10.0, 20.0, 30.0, 45.0, 55.0]
  selected_indices = [
      int(np.where(env.G == w)[0][0]) for w in selected_wealths
  ]

  header = f"{'Round j':<10} | " + " | ".join(
      [f"x = {w:.0f}" for w in selected_wealths]
  )
  print(header)
  print("-" * len(header))
  for j, pi_j in enumerate(pi_hist):
    row_str = f"j = {j:<6} | " + " | ".join(
        [f"Port {pi_j[idx]:<2}" for idx in selected_indices]
    )
    print(row_str)

  plot_figure_2(env, v_x0_hist, save_path="fig2.png")