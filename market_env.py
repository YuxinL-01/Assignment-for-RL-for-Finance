import numpy as np


class BinomialMarketEnv:
  """Binomial market environment with finite wealth grid projection and CARA utility."""

  def __init__(self):
    # ==========================================================
    # 1. Market Parameters (d = 10 stocks)
    # Constraints: d >= 10, r_plus > 0, r_minus in (-1, 0), pairwise distinct p_i
    # ==========================================================
    self.d = 10
    # Pairwise distinct weekly up-move probabilities p_i in (0, 1)
    self.p = np.linspace(0.46, 0.64, self.d)
    # Up-move and down-move returns (ordered from low-risk to high-risk stocks)
    self.r_plus = np.array(
            [0.20, 0.24, 0.28, 0.32, 0.36, 0.40, 0.45, 0.50, 0.55, 0.60]
    )
    self.r_minus = np.array(
            [-0.15, -0.18, -0.21, -0.24, -0.27, -0.30, -0.34, -0.38, -0.42, -0.46]
    )

    # ==========================================================
    # 2. Wealth Grid and Terminal Boundaries (0 < L < x0 < H)
    # ==========================================================
    self.L = 10.0  # Lower exit threshold (Low)
    self.x0 = 30.0  # Initial wealth x0
    self.H = 60.0  # Upper exit threshold (High)
    # Unit-spaced finite wealth grid G = {10, 11, ..., 59} (50 nonterminal states)
    self.G = np.arange(self.L, self.H, 1.0)
    self.n_states = len(self.G)
    self.x0_idx = int(np.where(self.G == self.x0)[0][0])

    # ==========================================================
    # 3. Utility Function and Discount Factor
    # ==========================================================
    self.alpha = 0.05  # CARA risk-aversion coefficient
    self.gamma = 0.95  # Weekly discount factor

    # ==========================================================
    # 4. Finite Portfolio Menu D (dollar allocations, non-negative, non-zero)
    # Constraints: min b(a) <= L, and A(x0) exhibits a risk-return trade-off
    # ==========================================================
    self.D = np.array(
            [
                # Portfolio 0: Conservative (cost = 10.0 <= L=10, moves +/- 1 to 2 dollars per week)
                [4.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                # Portfolio 1: Balanced-Low (cost = 15.0)
                [0.0, 3.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                # Portfolio 2: Balanced-Growth (cost = 25.0)
                [0.0, 0.0, 5.0, 5.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0],
                # Portfolio 3: Aggressive (cost = 30.0 <= x0=30, high expected return & variance)
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0],
                # Portfolio 4: High-Wealth Aggressive (cost = 45.0, unlocked when x >= 45)
                [0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 10.0, 10.0, 10.0, 10.0],
            ],
            dtype=float,
        )
    self.n_actions = len(self.D)
    self.costs = np.sum(self.D, axis=1)  # Total dollar outlay b(a) = sum_i a_i

    # State-dependent feasible action indices A(x) = {a in D : b(a) <= x}
    self.feasible_actions = [
        np.where(self.costs <= x)[0] for x in self.G
    ]

    # ==========================================================
    # 5. Precompute Exact Transition Probabilities and Expected Rewards
    # Used by Tasks 1 & 2 (known market law) and Task 3 policy evaluation
    # ==========================================================
    self._precompute_exact_model()

  def utility(self, y):
    """CARA exponential utility function: U_alpha(y) = 1 - exp(-alpha * y)."""
    return 1.0 - np.exp(-self.alpha * y)

  def _precompute_exact_model(self):
    """Enumerate all 2^10 = 1024 weekly market outcomes to compute exact R(x,a) and P(x'|x,a)."""
    # Binary matrix of shape (1024, 10): 1 = up-move, 0 = down-move
    bits = ((np.arange(1 << self.d)[:, None] >> np.arange(self.d)) & 1)
    # Weekly return matrix Z of shape (1024, 10)
    Z_all = np.where(bits == 1, self.r_plus, self.r_minus)
    # Outcome probabilities of shape (1024,)
    probs = np.prod(np.where(bits == 1, self.p, 1.0 - self.p), axis=1)

    # R_sa[s_idx, a_idx]: expected one-step utility E_Z[U_alpha(Y_{t+1})]
    # P_sa[s_idx, a_idx, next_s_idx]: transition probability to nonterminal state x' in G
    # (Terminal states Low and High have value 0, so they need not be stored explicitly)
    self.R_sa = np.full((self.n_states, self.n_actions), -np.inf)
    self.P_sa = np.zeros((self.n_states, self.n_actions, self.n_states))

    # Portfolio dollar profit/loss (a · Z) across all 1024 outcomes, shape (n_actions, 1024)
    port_pnl = self.D @ Z_all.T

    for s_idx, x in enumerate(self.G):
      for a_idx in self.feasible_actions[s_idx]:
        # Pre-projection next-week wealth Y_{t+1} = x + a · Z
        y_next = x + port_pnl[a_idx]

        # 1. Expected immediate utility evaluated at exact pre-projection wealth Y_{t+1}
        rewards = self.utility(y_next)
        self.R_sa[s_idx, a_idx] = np.dot(probs, rewards)

        # 2. Project surviving paths (L <= Y_{t+1} < H) downward onto grid G (no residual carried)
        alive_mask = (y_next >= self.L) & (y_next < self.H)
        if np.any(alive_mask):
          y_alive = y_next[alive_mask]
          p_alive = probs[alive_mask]
          next_indices = np.floor(y_alive - self.L).astype(int)
          np.add.at(self.P_sa[s_idx, a_idx], next_indices, p_alive)

  def step(self, s_idx, a_idx, rng):
    """Single-week stochastic transition simulator for Task 3 (Monte Carlo sampling)."""
    x = self.G[s_idx]
    up = rng.random(self.d) < self.p
    z = np.where(up, self.r_plus, self.r_minus)
    y_next = x + np.dot(self.D[a_idx], z)
    reward = self.utility(y_next)

    if y_next < self.L:
      return "Low", reward, True
    elif y_next >= self.H:
      return "High", reward, True
    else:
      next_s_idx = int(np.floor(y_next - self.L))
      return next_s_idx, reward, False

  def verify_requirements(self):
    """Verify assignment constraints and print summary statistics for the report."""
    print("=== Environment Parameter Verification ===")
    print(f"1. Number of stocks d = {self.d} (>= 10), pairwise distinct p_i: {len(np.unique(self.p)) == self.d}")
    print(f"2. Minimum portfolio cost min b(a) = {np.min(self.costs):.2f} <= L ({self.L:.2f})")

    mu_z = self.p * self.r_plus + (1.0 - self.p) * self.r_minus
    var_z = self.p * (1.0 - self.p) * (self.r_plus - self.r_minus) ** 2

    a_low = self.D[1]   # Portfolio 1 ($15 diversified)
    a_high = self.D[3]  # Portfolio 3 ($30 aggressive)
    print(
        f"3. Portfolio 1 (Conservative): E[a·Z] = {np.dot(a_low, mu_z):.4f}, "
        f"Var(a·Z) = {np.dot(a_low**2, var_z):.4f}"
    )
    print(
        f"   Portfolio 3 (Aggressive):   E[a·Z] = {np.dot(a_high, mu_z):.4f}, "
        f"Var(a·Z) = {np.dot(a_high**2, var_z):.4f}"
    )


if __name__ == "__main__":
  env = BinomialMarketEnv()
  env.verify_requirements()