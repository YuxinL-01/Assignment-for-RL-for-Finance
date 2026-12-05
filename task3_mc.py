import time
import matplotlib.pyplot as plt
import numpy as np
from market_env import BinomialMarketEnv


def compute_exact_benchmark(env):
  """
    Compute the exact optimal value v*(x) via Policy Iteration to serve as the Task 3 benchmark.
    """
  policy = np.zeros(env.n_states, dtype=int)
  state_indices = np.arange(env.n_states)
  eye = np.eye(env.n_states, dtype=float)

  while True:
    r_pi = env.R_sa[state_indices, policy]
    p_pi = env.P_sa[state_indices, policy, :]
    v_pi = np.linalg.solve(eye - env.gamma * p_pi, r_pi)

    q_pi = env.R_sa + env.gamma * (env.P_sa @ v_pi)
    new_policy = policy.copy()
    stable = True
    for s_idx in range(env.n_states):
      if np.max(q_pi[s_idx]) > q_pi[s_idx, policy[s_idx]] + 1e-12:
        new_policy[s_idx] = int(np.argmax(q_pi[s_idx]))
        stable = False
    if stable:
      return v_pi, policy
    policy = new_policy


def evaluate_policy_under_known_law(env, greedy_actions, epsilon=0.0):
  """
    Evaluate a frozen policy pi_n from x_0 under the known market law:
      - If epsilon == 0.0 (Exploring Starts), evaluate the deterministic greedy policy.
      - If epsilon > 0.0 (On-policy eps-greedy), retain exploration probabilities:
            pi_n(a | x) = (1 - eps) * 1{a == g_n(x)} + eps / |A(x)|
    """
  r_pi = np.zeros(env.n_states, dtype=float)
  p_pi = np.zeros((env.n_states, env.n_states), dtype=float)

  for s_idx in range(env.n_states):
    feasible = env.feasible_actions[s_idx]
    n_feas = len(feasible)
    g_a = greedy_actions[s_idx]

    if epsilon == 0.0:
      r_pi[s_idx] = env.R_sa[s_idx, g_a]
      p_pi[s_idx, :] = env.P_sa[s_idx, g_a, :]
    else:
      probs = np.full(n_feas, epsilon / n_feas, dtype=float)
      g_pos = int(np.where(feasible == g_a)[0][0])
      probs[g_pos] += 1.0 - epsilon

      r_pi[s_idx] = np.dot(probs, env.R_sa[s_idx, feasible])
      p_pi[s_idx, :] = probs @ env.P_sa[s_idx, feasible, :]

  eye = np.eye(env.n_states, dtype=float)
  v_pi = np.linalg.solve(eye - env.gamma * p_pi, r_pi)
  return v_pi[env.x0_idx]


def select_greedy_action(q_row, feasible):
  """
    Fixed tie-breaking rule: among feasible actions maximizing q_hat(x, a),
    select the one with the smallest portfolio index in menu D.
    """
  feas_q = q_row[feasible]
  max_val = np.max(feas_q)
  best_positions = np.where(np.abs(feas_q - max_val) <= 1e-12)[0]
  return int(feasible[best_positions[0]])


def run_first_visit_mc_control(
    env, mode="es", epsilon=0.0, n_episodes=5000, checkpoints=None, seed=42
):
  """
    First-Visit Monte Carlo Control (Sutton & Barto §§5.3-5.4; Lecture 4 Algorithms 4 & 5).
    """
  t0 = time.time()
  rng = np.random.default_rng(seed)

  q_hat = np.zeros((env.n_states, env.n_actions), dtype=float)
  visit_counts = np.zeros((env.n_states, env.n_actions), dtype=int)

  feas_lists = [fa.tolist() for fa in env.feasible_actions]
  greedy_policy = [
      select_greedy_action(q_hat[s], env.feasible_actions[s])
      for s in range(env.n_states)
  ]

  all_feasible_pairs = [
      (s_idx, a_idx)
      for s_idx in range(env.n_states)
      for a_idx in feas_lists[s_idx]
  ]
  n_total_pairs = len(all_feasible_pairs)

  # Precompute expected pnl outcomes (1024 per action) to sample 1 integer per step instead of 10 floats!
  bits = (np.arange(1 << env.d)[:, None] >> np.arange(env.d)) & 1
  Z_all = np.where(bits == 1, env.r_plus, env.r_minus)
  probs = np.prod(np.where(bits == 1, env.p, 1.0 - env.p), axis=1)
  cum_probs = np.cumsum(probs)
  cum_probs[-1] = 1.0
  port_pnl = env.D @ Z_all.T  # shape: (n_actions, 1024)

  checkpoint_set = set(checkpoints) if checkpoints is not None else set()
  checkpoint_results = {}

  G_arr = env.G
  L_val = env.L
  H_val = env.H
  alpha_val = env.alpha
  gamma_val = env.gamma

  # Pre-draw uniform numbers in large batches
  u_buf = rng.random(200000)
  u_idx = 0

  for ep in range(1, n_episodes + 1):
    if mode == "es":
      s_curr, a_curr = all_feasible_pairs[int(rng.integers(0, n_total_pairs))]
    else:
      s_curr = env.x0_idx
      f_list = feas_lists[s_curr]
      if rng.random() < epsilon:
        a_curr = f_list[int(rng.integers(0, len(f_list)))]
      else:
        a_curr = greedy_policy[s_curr]

    trajectory = []
    while True:
      if u_idx >= 200000:
        u_buf = rng.random(200000)
        u_idx = 0
      u = u_buf[u_idx]
      u_idx += 1

      outcome_idx = int(np.searchsorted(cum_probs, u))
      y_next = G_arr[s_curr] + port_pnl[a_curr, outcome_idx]
      reward = 1.0 - np.exp(-alpha_val * y_next)

      trajectory.append((s_curr, a_curr, reward))

      if y_next < L_val or y_next >= H_val:
        break

      s_curr = int(y_next - L_val)
      if mode == "es":
        a_curr = greedy_policy[s_curr]
      else:
        f_list = feas_lists[s_curr]
        if rng.random() < epsilon:
          a_curr = f_list[int(rng.integers(0, len(f_list)))]
        else:
          a_curr = greedy_policy[s_curr]

    # First-visit timestamps
    first_visit_step = {}
    for t, (s_t, a_t, _) in enumerate(trajectory):
      if (s_t, a_t) not in first_visit_step:
        first_visit_step[(s_t, a_t)] = t

    # Backward return accumulation & sample mean update
    G = 0.0
    visited_states = set()
    for t in range(len(trajectory) - 1, -1, -1):
      s_t, a_t, r_next = trajectory[t]
      G = r_next + gamma_val * G
      if first_visit_step[(s_t, a_t)] == t:
        visit_counts[s_t, a_t] += 1
        q_hat[s_t, a_t] += (G - q_hat[s_t, a_t]) / visit_counts[s_t, a_t]
        visited_states.add(s_t)

    for s_t in visited_states:
      greedy_policy[s_t] = select_greedy_action(
          q_hat[s_t], env.feasible_actions[s_t]
      )

    if ep in checkpoint_set:
      eval_eps = 0.0 if mode == "es" else epsilon
      v_pi_x0 = evaluate_policy_under_known_law(
          env, np.array(greedy_policy), epsilon=eval_eps
      )
      checkpoint_results[ep] = {
          "v_x0": v_pi_x0,
          "g_x0": int(greedy_policy[env.x0_idx]),
      }

  elapsed = time.time() - t0
  print(
      f"Completed mode='{mode}' (eps={epsilon}) in {elapsed:.2f}s", flush=True
  )
  return np.array(greedy_policy), q_hat, checkpoint_results


def simulate_fresh_episodes(
    env, greedy_actions, epsilon=0.0, n_test=2000, seed=123
):
  """
    Test a trained policy from x_0 on fresh episodes to measure exit fractions and mean weeks.
    """
  rng = np.random.default_rng(seed)
  low_exits = 0
  high_exits = 0
  total_weeks = 0

  feas_lists = [fa.tolist() for fa in env.feasible_actions]
  bits = (np.arange(1 << env.d)[:, None] >> np.arange(env.d)) & 1
  Z_all = np.where(bits == 1, env.r_plus, env.r_minus)
  probs = np.prod(np.where(bits == 1, env.p, 1.0 - env.p), axis=1)
  cum_probs = np.cumsum(probs)
  cum_probs[-1] = 1.0
  port_pnl = env.D @ Z_all.T

  G_arr = env.G
  L_val = env.L
  H_val = env.H

  u_buf = rng.random(200000)
  u_idx = 0

  for _ in range(n_test):
    s_curr = env.x0_idx
    weeks = 0
    while True:
      if epsilon == 0.0:
        a_curr = int(greedy_actions[s_curr])
      else:
        f_list = feas_lists[s_curr]
        if rng.random() < epsilon:
          a_curr = f_list[int(rng.integers(0, len(f_list)))]
        else:
          a_curr = int(greedy_actions[s_curr])

      if u_idx >= 200000:
        u_buf = rng.random(200000)
        u_idx = 0
      u = u_buf[u_idx]
      u_idx += 1

      outcome_idx = int(np.searchsorted(cum_probs, u))
      y_next = G_arr[s_curr] + port_pnl[a_curr, outcome_idx]
      weeks += 1

      if y_next < L_val:
        low_exits += 1
        break
      elif y_next >= H_val:
        high_exits += 1
        break
      else:
        s_curr = int(y_next - L_val)

    total_weeks += weeks

  return {
      "low_frac": low_exits / n_test,
      "high_frac": high_exits / n_test,
      "mean_weeks": total_weeks / n_test,
  }


def plot_figure_3(
    env, v_star_x0, checkpoints, results_dict, save_path="fig3.png"
):
  """
    Generate Figure 3: Plot optimality gap v*(x_0) - v_{pi_n}(x_0) against training episodes n.
    """
  plt.figure(figsize=(8.0, 4.8), dpi=300)

  styles = [
      ("Exploring Starts", "#1f77b4", "o", "-"),
      ("On-policy eps = 0.05", "#2ca02c", "s", "--"),
      ("On-policy eps = 0.20", "#ff7f0e", "^", "-."),
  ]

  for label, color, marker, ls in styles:
    cp_res = results_dict[label]
    gaps = [v_star_x0 - cp_res[ep]["v_x0"] for ep in checkpoints]
    plt.plot(
        checkpoints,
        gaps,
        label=label,
        color=color,
        marker=marker,
        linestyle=ls,
        linewidth=2.0,
        markersize=6,
    )

  plt.axhline(
      0.0, color="black", linestyle=":", linewidth=1.1, label="Optimal gap = 0"
  )
  plt.xscale("log")
  plt.xticks(checkpoints, [str(c) for c in checkpoints])
  plt.title(
      f"Task 3: First-Visit MC Control Optimality Gap at $x_0 = {env.x0:.0f}$",
      fontsize=12,
      pad=10,
  )
  plt.xlabel("Training Episodes $n$ (log scale)", fontsize=11)
  plt.ylabel(r"Optimality Gap $v^*(x_0) - v_{\pi_n}(x_0)$", fontsize=11)
  plt.grid(True, which="both", linestyle=":", alpha=0.6)
  plt.legend(loc="upper right", frameon=True, fontsize=10)
  plt.tight_layout()
  plt.savefig(save_path)
  plt.close()
  print(f"Saved Figure 3 to {save_path}")


if __name__ == "__main__":
  env = BinomialMarketEnv()
  v_star, pi_star = compute_exact_benchmark(env)
  v_star_x0 = v_star[env.x0_idx]

  N_EPISODES = 5000
  CHECKPOINTS = [50, 200, 500, 1500, 3000, 5000]
  EPS_1 = 0.05
  EPS_2 = 0.20

  print("=== Task 3: First-Visit Monte Carlo Control ===")
  print(f"Benchmark v*(x0 = {env.x0:.0f}): {v_star_x0:.6f}")
  print(f"Benchmark optimal portfolio at x0: Port {pi_star[env.x0_idx]}")
  print(
      f"Training episodes budget: {N_EPISODES}, Checkpoints: {CHECKPOINTS}\n",
      flush=True,
  )

  # Run 1: Exploring Starts (seed = 42)
  pi_es, _, cp_es = run_first_visit_mc_control(
      env,
      mode="es",
      epsilon=0.0,
      n_episodes=N_EPISODES,
      checkpoints=CHECKPOINTS,
      seed=42,
  )

  # Run 2: On-policy epsilon-greedy with eps = 0.05 (seed = 43)
  pi_eps1, _, cp_eps1 = run_first_visit_mc_control(
      env,
      mode="eps_greedy",
      epsilon=EPS_1,
      n_episodes=N_EPISODES,
      checkpoints=CHECKPOINTS,
      seed=43,
  )

  # Run 3: On-policy epsilon-greedy with eps = 0.20 (seed = 44)
  pi_eps2, _, cp_eps2 = run_first_visit_mc_control(
      env,
      mode="eps_greedy",
      epsilon=EPS_2,
      n_episodes=N_EPISODES,
      checkpoints=CHECKPOINTS,
      seed=44,
  )

  results_dict = {
      "Exploring Starts": cp_es,
      "On-policy eps = 0.05": cp_eps1,
      "On-policy eps = 0.20": cp_eps2,
  }

  print("\n=== Figure 3 Checkpoint Gaps & Greedy Actions g_n(x0) ===")
  for name, cp_res in results_dict.items():
    first_ep, last_ep = CHECKPOINTS[0], CHECKPOINTS[-1]
    gap_first = v_star_x0 - cp_res[first_ep]["v_x0"]
    gap_last = v_star_x0 - cp_res[last_ep]["v_x0"]
    g_first = cp_res[first_ep]["g_x0"]
    g_last = cp_res[last_ep]["g_x0"]
    print(f"[{name}]")
    print(
        f"  First checkpoint (n={first_ep}): gap = {gap_first:.4f}, g_n(x0) ="
        f" Port {g_first}"
    )
    print(
        f"  Last checkpoint  (n={last_ep}): gap = {gap_last:.4f}, g_n(x0) = Port"
        f" {g_last}"
    )

  plot_figure_3(env, v_star_x0, CHECKPOINTS, results_dict, save_path="fig3.png")

  # Table 2: Test final Exploring Starts policy vs final eps=0.20 policy on 2,000 fresh episodes
  N_TEST = 2000
  stats_es = simulate_fresh_episodes(
      env, pi_es, epsilon=0.0, n_test=N_TEST, seed=101
  )
  stats_eps2 = simulate_fresh_episodes(
      env, pi_eps2, epsilon=EPS_2, n_test=N_TEST, seed=102
  )

  print(
      f"\n=== Table 2 Data: Fresh Episode Evaluation from x0 ({N_TEST}"
      " episodes) ==="
  )
  print(
      f"{'Policy':<26} | {'Lower Exit (Low)':<18} | {'Upper Exit (High)':<18} |"
      f" {'Mean Weeks (tau)':<16}"
  )
  print("-" * 86)
  print(
      f"{'Final Exploring Starts':<26} | {stats_es['low_frac']:<18.4f} | "
      f"{stats_es['high_frac']:<18.4f} | {stats_es['mean_weeks']:<16.2f}"
  )
  print(
      f"{'Final eps-greedy (0.20)':<26} | {stats_eps2['low_frac']:<18.4f} | "
      f"{stats_eps2['high_frac']:<18.4f} | {stats_eps2['mean_weeks']:<16.2f}"
  )

  print("\n=== Learned Greedy Portfolios g_N(x) at Key Wealth Levels ===")
  for w in [10.0, 20.0, 30.0, 45.0, 55.0]:
    idx = int(np.where(env.G == w)[0][0])
    print(
        f"x = {w:.0f} | Optimal pi*: Port {pi_star[idx]} | "
        f"ES pi_N: Port {pi_es[idx]} | eps=0.20 g_N: Port {pi_eps2[idx]}"
    )