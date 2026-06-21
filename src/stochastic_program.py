"""
Multistage stochastic program (MSP) for coordinated bidding (eq. 10).

Builds and solves the convex QP defined by the scenario tree.
Because the problem is stage-separable and the tree is finite, we solve
it as a single large deterministic equivalent QP.

DCP compliance:
- Reward R_t = P @ vol - b @ vol² (concave quadratic = linear - convex).
- Storage balance s_th = s_{prev,h} - y_plus_h + η * y_neg_h, where
  y_plus = max(y,0) and y_neg = max(-y,0) are auxiliary nonneg variables
  introduced so that the balance is linear in the decision variables.

Solver: CVXPY with CLARABEL (open-source conic solver).
"""

from __future__ import annotations

import numpy as np
import cvxpy as cp

from params import StorageParams, MarketParams
from price_model import price_impact_slopes, tradeable_hours
from scenario_tree import ScenarioTree


def solve_coordinated(
    tree: ScenarioTree,
    storage: StorageParams,
    market: MarketParams,
    p1: np.ndarray | None = None,
    verbose: bool = False,
) -> dict:
    """
    Solve the coordinated bidding problem on the scenario tree (eq. 10).

    Decision variables per node (t, k):
    - y[(t,k)]:     positions (H,) — the net position for each delivery hour
    - yp[(t,k)]:    max(y, 0) ≥ 0 — dispatch / sell part
    - yn[(t,k)]:    max(-y, 0) ≥ 0 — inject / buy part (y = yp - yn)
    - s[(t,k)]:     projected storage levels (H,)

    At t=0: bidding function y0 (H, Z+1) with monotonicity constraint.

    Returns dict with 'objective', 'y0', 'status'.
    """
    T = market.T
    H = market.H
    Z = market.Z
    eta = storage.efficiency
    y_bar = storage.power_mw
    s_bar = storage.energy_mwh
    S0 = storage.initial_soc
    inflow = storage.inflow_mw

    b = price_impact_slopes(market)   # (T+1, H)
    price_grid = np.array(market.price_grid())

    # ── Stage 0: bidding function ──────────────────────────────────────────
    y0 = cp.Variable((H, Z + 1), name="y0")

    # ── Per-node decision variables ────────────────────────────────────────
    y_vars:  dict[tuple[int,int], cp.Variable] = {}
    yp_vars: dict[tuple[int,int], cp.Variable] = {}   # max(y, 0)
    yn_vars: dict[tuple[int,int], cp.Variable] = {}   # max(-y, 0)
    s_vars:  dict[tuple[int,int], cp.Variable] = {}

    for t in range(1, T + 1):
        for node in tree.nodes[t]:
            k = node.node_id
            y_vars[(t,k)]  = cp.Variable(H, name=f"y_{t}_{k}")
            yp_vars[(t,k)] = cp.Variable(H, nonneg=True, name=f"yp_{t}_{k}")
            yn_vars[(t,k)] = cp.Variable(H, nonneg=True, name=f"yn_{t}_{k}")
            s_vars[(t,k)]  = cp.Variable(H, name=f"s_{t}_{k}")

    constraints = []
    objective_terms = []

    # ── DA stage (t = 1) ───────────────────────────────────────────────────
    da_node = tree.nodes[1][0]
    p1_tree = da_node.price if p1 is None else p1
    y1   = y_vars[(1, 0)]
    yp1  = yp_vars[(1, 0)]
    yn1  = yn_vars[(1, 0)]
    s1   = s_vars[(1, 0)]

    # Bidding function monotonicity: y0[h, z-1] ≥ y0[h, z]
    for z in range(1, Z + 1):
        constraints.append(y0[:, z - 1] >= y0[:, z])

    # Expected position from bidding function at tree DA prices
    y1_base = y0[:, 0]
    for z in range(Z):
        frac = float(np.mean(p1_tree >= price_grid[z]))
        y1_base = y1_base + frac * (y0[:, z + 1] - y0[:, z])
    constraints.append(y1 == y1_base)
    constraints.append(y1 == yp1 - yn1)
    constraints.append(y1 >= -y_bar)
    constraints.append(y1 <= y_bar)

    # Day-ahead reward: R_1 = -<P_1, y_1>
    objective_terms.append(-da_node.probability * (p1_tree @ y1))

    # Storage balance at t = 1: s_{1h} = s_{1,h-1} - yp1[h] + η*yn1[h] + inflow
    hours1 = tradeable_hours(1, H, T)
    s_init = np.full(H, S0)
    for i, h in enumerate(hours1):
        s_prev_h = s_init[h - 1] if h > 0 else S0
        constraints.append(s1[h] == s_prev_h - yp1[h] + eta * yn1[h] + inflow)
    constraints.append(s1 >= 0)
    constraints.append(s1 <= s_bar)

    # ── Intraday stages t = 2, …, T ────────────────────────────────────────
    for t in range(2, T + 1):
        hours_t = tradeable_hours(t, H, T)
        b_t = b[t]

        for node in tree.nodes[t]:
            k = node.node_id
            q_k = node.probability
            p_t = node.price
            parent_id = node.parent_id

            y_t  = y_vars[(t, k)]
            yp_t = yp_vars[(t, k)]
            yn_t = yn_vars[(t, k)]
            s_t  = s_vars[(t, k)]

            y_prev = y_vars[(t - 1, parent_id)]
            s_prev = s_vars[(t - 1, parent_id)]

            # Intraday reward R_t = P @ vol - b @ vol² (concave quadratic, DCP)
            vol = y_prev[hours_t] - y_t[hours_t]
            reward = p_t[hours_t] @ vol - cp.sum(cp.multiply(b_t[hours_t], cp.square(vol)))
            objective_terms.append(q_k * reward)

            # Split: y_t = yp_t - yn_t
            constraints.append(y_t == yp_t - yn_t)
            constraints.append(y_t >= -y_bar)
            constraints.append(y_t <= y_bar)

            # Storage balance: s_{th} = s_{t,h-1} - yp_t[h] + η*yn_t[h] + inflow
            s_start = s_prev[hours_t[0] - 1] if hours_t[0] > 0 else s_prev[0]
            for i, h in enumerate(hours_t):
                s_prev_h = s_start if i == 0 else s_t[hours_t[i - 1]]
                constraints.append(s_t[h] == s_prev_h - yp_t[h] + eta * yn_t[h] + inflow)

            constraints.append(s_t >= 0)
            constraints.append(s_t <= s_bar)

            # Terminal SOC constraint: s_{TH} = S_0
            if t == T:
                constraints.append(s_t[H - 1] == S0)

    # ── Solve ────────────────────────────────────────────────────────────────
    prob = cp.Problem(cp.Maximize(sum(objective_terms)), constraints)
    prob.solve(solver=cp.CLARABEL, verbose=verbose)

    return {
        "objective": prob.value,
        "y0": y0.value,
        "status": prob.status,
        "y_vars": {k: v.value for k, v in y_vars.items()},
        "s_vars": {k: v.value for k, v in s_vars.items()},
    }
