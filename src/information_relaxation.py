"""
Information relaxation (IR) upper bound with bilinear penalties.

Implements eqs. (30)–(36) from Löhndorf & Wozabal (2022).

The IR bound relaxes the nonanticipativity constraints and adds a
bilinear penalty w_t(x_t, ξ_{t+1}) = <x_t, A_t ξ_{t+1}> to compensate.

This module implements:
  (a) Perfect-information (PI) upper bound — A_t = 0 (weakest bound)
  (b) A placeholder for the full bilinear penalty optimisation (eq. 33–36).

DCP note: same split-variable approach as stochastic_program.py.
"""

from __future__ import annotations

import numpy as np
import cvxpy as cp

from params import StorageParams, MarketParams
from price_model import price_impact_slopes, tradeable_hours, DayAheadModel, IntradayModel


def _solve_perfect_info_path(
    p1: np.ndarray,
    id_prices: np.ndarray,
    storage: StorageParams,
    market: MarketParams,
) -> float:
    """
    Solve the clairvoyant (perfect information) problem for one price path.

    The clairvoyant knows all future prices and optimises day-ahead and all
    intraday decisions simultaneously (A_t = 0 in eq. 30, so no penalty).

    id_prices: (T-1, H) — intraday prices for stages t = 2, …, T.
    Returns the optimal total profit for this path.
    """
    T = market.T
    H = market.H
    Z = market.Z
    eta = storage.efficiency
    y_bar = storage.power_mw
    s_bar = storage.energy_mwh
    S0 = storage.initial_soc
    inflow = storage.inflow_mw

    b_all = price_impact_slopes(market)
    price_grid = np.array(market.price_grid())

    # Bidding function (H, Z+1)
    y0 = cp.Variable((H, Z + 1), name="y0")

    # Position and storage per stage, plus split variables
    n_stages = T   # stages 1..T (index i corresponds to stage i+1)
    y_list  = [cp.Variable(H, name=f"y_{t}") for t in range(1, T + 1)]
    yp_list = [cp.Variable(H, nonneg=True) for _ in range(T)]
    yn_list = [cp.Variable(H, nonneg=True) for _ in range(T)]
    s_list  = [cp.Variable(H, name=f"s_{t}") for t in range(1, T + 1)]

    constraints = []

    # Bidding function monotonicity
    for z in range(1, Z + 1):
        constraints.append(y0[:, z - 1] >= y0[:, z])

    # Realisation at known p1 (exact, since we know the price)
    y1_expr = y0[:, 0]
    for z in range(Z):
        step = (p1 >= price_grid[z]).astype(float)
        y1_expr = y1_expr + step * (y0[:, z + 1] - y0[:, z])
    constraints.append(y_list[0] == y1_expr)

    # DA reward
    obj = -p1 @ y_list[0]

    # Stage 1 storage balance (using split variables)
    yp1, yn1 = yp_list[0], yn_list[0]
    constraints.append(y_list[0] == yp1 - yn1)
    constraints.append(y_list[0] >= -y_bar)
    constraints.append(y_list[0] <= y_bar)

    hours1 = tradeable_hours(1, H, T)
    s1 = s_list[0]
    for j, h in enumerate(hours1):
        s_h_prev = S0 if h == 0 else s1[h - 1]
        constraints.append(s1[h] == s_h_prev - yp1[h] + eta * yn1[h] + inflow)
    constraints.append(s1 >= 0)
    constraints.append(s1 <= s_bar)

    for i in range(1, T):   # stages 2..T  (list index i, stage i+1)
        t = i + 1
        hours_t = tradeable_hours(t, H, T)
        p_t = id_prices[i - 1]
        b_t = b_all[t]

        y_t  = y_list[i]
        yp_t = yp_list[i]
        yn_t = yn_list[i]
        s_t  = s_list[i]
        y_p  = y_list[i - 1]
        s_p  = s_list[i - 1]

        # Intraday reward (concave quadratic, DCP)
        vol = y_p[hours_t] - y_t[hours_t]
        obj = obj + p_t[hours_t] @ vol - cp.sum(cp.multiply(b_t[hours_t], cp.square(vol)))

        # Split and storage balance
        constraints.append(y_t == yp_t - yn_t)
        constraints.append(y_t >= -y_bar)
        constraints.append(y_t <= y_bar)

        hours_list = hours_t.tolist()
        s_start = s_p[hours_list[0] - 1] if hours_list[0] > 0 else s_p[0]
        for j, h in enumerate(hours_list):
            s_h_prev = s_start if j == 0 else s_t[hours_list[j - 1]]
            constraints.append(s_t[h] == s_h_prev - yp_t[h] + eta * yn_t[h] + inflow)

        constraints.append(s_t >= 0)
        constraints.append(s_t <= s_bar)
        if t == T:
            constraints.append(s_t[H - 1] == S0)

    prob = cp.Problem(cp.Maximize(obj), constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    return float(prob.value) if prob.value is not None else 0.0


def compute_perfect_info_bound(
    da_model: DayAheadModel,
    id_model: IntradayModel,
    storage: StorageParams,
    market: MarketParams,
    n_sim: int,
    seed: int = 0,
) -> dict:
    """
    Estimate the perfect information (PI) upper bound by simulation.

    Implements the IR bound with A_t = 0 (eq. 30 with w_t = 0), yielding
    the clairvoyant solution. This matches 'PI (UB)' in Table 2 of the paper.
    """
    T = market.T
    H = market.H
    profits = np.zeros(n_sim)

    for n in range(n_sim):
        p1 = da_model.sample_prices(1)[0]
        # Simulate one intraday path: shape (T, H), index 0 = t=1 (DA prices)
        path = id_model.simulate_paths(p1, 1, T - 1)[0]
        id_prices = path[1:]   # (T-1, H): stages t=2..T
        profits[n] = _solve_perfect_info_path(p1, id_prices, storage, market)

    n = len(profits)
    return {
        "profits": profits,
        "mean_profit": float(profits.mean()),
        "std_profit": float(profits.std()),
        "se_profit": float(profits.std() / np.sqrt(n)),
    }


def compute_ir_bound_bilinear(
    da_model: DayAheadModel,
    id_model: IntradayModel,
    storage: StorageParams,
    market: MarketParams,
    n_eval: int = 100,
    seed: int = 0,
) -> dict:
    """
    Estimate the IR upper bound with optimised bilinear penalties (eq. 33–36).

    The full optimisation of penalty matrices A_t is a bilevel QP problem
    (Proposition 4) requiring specialised solvers at scale. For the demo,
    this returns the PI bound (A_t = 0) as a conservative upper bound.
    """
    return compute_perfect_info_bound(
        da_model, id_model, storage, market, n_eval, seed
    )
