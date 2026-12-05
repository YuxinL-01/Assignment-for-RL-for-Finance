# MH6832 Assignment 1: Portfolio Optimization in a Binomial Market

This repository contains the Python implementation for **MH6832 (Reinforcement Learning for Finance) Assignment 1**, comparing Value Iteration, Policy Iteration, and First-Visit Monte Carlo Control on a discrete-wealth binomial financial market.

## Repository Structure

* `market_env.py`: Defines the shared binomial market model (d = 10 independent stocks), discrete wealth grid G = {10, 11, ..., 59} with absorbing boundaries `Low` (L = 10) and `High` (H = 60), the non-trivial finite portfolio menu D, CARA utility reward U(y) = 1 - exp(-alpha * y), exact transition kernel P(x' | x, a) and expected reward r(x, a) precomputation, and single-step environment dynamics.
* `task1_vi.py`: Implements **Task 1 (Value Iteration)** using the Bellman optimality operator B* with stopping tolerance eta = 1e-8. Generates **Figure 1** (`fig1.png`) and prints the converged value v<sub>final</sub>(x<sub>0</sub>) and greedy optimal portfolio a*(x<sub>0</sub>).
* `task2_pi.py`: Implements **Task 2 (Policy Iteration)** with exact linear-system policy evaluation and the tie-breaking rule (*keep current portfolio in a tie*). Generates **Figure 2** (`fig2.png`), prints **Table 1** portfolio evolutions across selected wealth levels, and verifies numerical agreement with Task 1 to establish the exact benchmark v*.
* `task3_mc.py`: Implements **Task 3 (First-Visit Monte Carlo Control)** comparing Exploring Starts (Algorithm 4) and two On-Policy epsilon-greedy policies (epsilon = 0.05 and epsilon = 0.20, Algorithm 5). Generates **Figure 3** (`fig3.png`) evaluating optimality gaps v*(x<sub>0</sub>) - v<sub>π<sub>n</sub></sub>(x<sub>0</sub>) across training checkpoints and prints **Table 2** fresh-episode exit statistics.

## Dependencies & Setup

* **Python**: Python 3.9 or higher
* **Required Packages**: `numpy`, `matplotlib`

Install dependencies using `pip`:

```bash
pip install numpy matplotlib
```

## Exact Commands to Reproduce All Results

Run the scripts from the root directory of this repository in the following order:

1. **Verify Environment & Parameter Constraints (Optional)**
   ```bash
   python market_env.py
   ```
   Verifies d >= 10 pairwise distinct p<sub>i</sub>, minimum portfolio cost min b(a) <= L, and the risk-return trade-off at x<sub>0</sub> = 30.

2. **Task 1 — Value Iteration (Reproduces Figure 1)**
   ```bash
   python task1_vi.py
   ```
   * Outputs `fig1.png` in the current directory and prints v<sub>final</sub>(x<sub>0</sub>) = 16.99912623 and greedy portfolio a*(x<sub>0</sub>) = Portfolio 2.

3. **Task 2 — Policy Iteration (Reproduces Figure 2 and Table 1)**
   ```bash
   python task2_pi.py
   ```
   * Outputs `fig2.png` in the current directory, prints Table 1 portfolio choices at wealth levels x in {10, 20, 30, 45, 55} across rounds j = 0, ..., 4, and verifies max |v<sub>PI</sub>(x) - v<sub>VI</sub>(x)| = 1.820e-7.

4. **Task 3 — First-Visit Monte Carlo Control (Reproduces Figure 3 and Table 2)**
   ```bash
   python task3_mc.py
   ```
   * Outputs `fig3.png` in the current directory, prints checkpoint optimality gaps and greedy actions g<sub>n</sub>(x<sub>0</sub>) for all three runs (`seed=42, 43, 44`), and prints Table 2 fresh-episode evaluation metrics (`2,000` episodes, `seed=101, 102`).
