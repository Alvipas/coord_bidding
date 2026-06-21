"""
Reoptimization heuristic (RH) and sequential bidding policies.

Implements eqs. (26)–(29) from Löhndorf & Wozabal (2022).

DCP note: storage balance and reward use auxiliary split variables
(yp = max(y,0), yn = max(-y,0)) so all constraints are linear.
Reward R_t = P @ vol - b @ vol² is concave quadratic (DCP).
"""

from __future__ import annotations

import numpy as np
import cvxpy as cp

from params import StorageParams, MarketParams
from price_model import price_impact_slopes, tradeable_hours, DayAheadModel, IntradayModel
from storage import apply_bidding_function, reward_day_ahead


# ── Deterministic lookahead QP (one sample path) ──────────────────────────

def _solve_lookahead(
    y_prev: np.ndarray,
    s_prev: np.ndarray,
    prices: np.ndarray,
    b_all: np.ndarray,
    storage: StorageParams,
    market: MarketParams,
    t_start: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Solve the deterministic QP from stage t_start to T (eq. 27 / eq. 29).

    prices: (T - t_start + 1, H) — price for each remaining stage.
    Returns (y_t, s_t, immediate_reward) for the first stage t_start.
    """
    T = market.T
    H = market.H
    eta = storage.efficiency
    y_bar = storage.power_mw
    s_bar = storage.energy_mwh
    S0 = storage.initial_soc
    inflow = storage.inflow_mw

    stages = list(range(t_start, T + 1))
    n_stages = len(stages)

    # Broadcast prices if only current stage price is given (greedy/sequential)
    if prices.shape[0] < n_stages:
        prices = np.tile(prices[-1], (n_stages, 1))

    y_vars = [cp.Variable(H, name=f"y_{s}") for s in stages]
    yp_vars = [cp.Variable(H, nonneg=True) for _ in stages]
    yn_vars = [cp.Variable(H, nonneg=True) for _ in stages]
    s_vars = [cp.Variable(H, name=f"s_{s}") for s in stages]

    constraints = []
    obj_terms = []

    for i, s in enumerate(stages):
        hours_s = tradeable_hours(s, H, T)
        p_s = prices[i]
        b_s = b_all[s]

        y_p  = y_vars[i - 1]  if i > 0 else cp.Constant(y_prev)
        s_p  = s_vars[i - 1]  if i > 0 else cp.Constant(s_prev)
        yp_i = yp_vars[i]
        yn_i = yn_vars[i]
        y_i  = y_vars[i]
        s_i  = s_vars[i]

        # Reward: P @ vol - b @ vol²  (eq. 14)
        vol = y_p[hours_s] - y_i[hours_s]
        obj_terms.append(p_s[hours_s] @ vol - cp.sum(cp.multiply(b_s[hours_s], cp.square(vol))))

        # Split: y = yp - yn
        constraints.append(y_i == yp_i - yn_i)
        constraints.append(y_i >= -y_bar)
        constraints.append(y_i <= y_bar)

        # Storage balance: s_h = s_{h-1} - yp[h] + η*yn[h] + inflow
        hours_list = hours_s.tolist()
        s_start_h = s_p[hours_list[0] - 1] if hours_list[0] > 0 else s_p[0]
        for j, h in enumerate(hours_list):
            s_h_prev = s_start_h if j == 0 else s_i[hours_list[j - 1]]
            constraints.append(s_i[h] == s_h_prev - yp_i[h] + eta * yn_i[h] + inflow)

        constraints.append(s_i >= 0)
        constraints.append(s_i <= s_bar)
        if s == T:
            constraints.append(s_i[H - 1] == S0)

    prob = cp.Problem(cp.Maximize(sum(obj_terms)), constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)

    if prob.status not in ("optimal", "optimal_inaccurate") or y_vars[0].value is None:
        return y_prev.copy(), s_prev.copy(), 0.0

    y_t  = y_vars[0].value
    s_t  = s_vars[0].value
    # Immediate reward for this stage only
    hours_t = tradeable_hours(t_start, H, T)
    vol_t = y_prev[hours_t] - y_t[hours_t]
    r_t = float(prices[0][hours_t] @ vol_t
                - b_all[t_start][hours_t] @ (vol_t ** 2))
    return y_t, s_t, r_t


# ── RH policy simulation ───────────────────────────────────────────────────

def simulate_rh_policy(
    y0_opt: np.ndarray,
    price_grid: np.ndarray,
    da_model: DayAheadModel,
    id_model: IntradayModel,
    storage: StorageParams,
    market: MarketParams,
    n_sim: int,
    seed: int = 0,
) -> dict:
    """
    Simulate the reoptimization heuristic (RH) out-of-sample (eq. 27).

    y0_opt: optimal DA bidding function, shape (H, Z+1).
    Returns dict with 'profits' (n_sim,), 'mean_profit', 'se_profit'.
    """
    rng = np.random.default_rng(seed)
    T = market.T
    H = market.H
    b_all = price_impact_slopes(market)
    profits = np.zeros(n_sim)
    S0 = storage.initial_soc

    for n in range(n_sim):
        p1 = da_model.sample_prices(1)[0]
        # id_paths[i] = price at stage i+2 (stages 2..T)
        id_paths = id_model.simulate_paths(p1, 1, T - 1)[0]  # (T, H): index 0=t=1

        # Apply bidding function (eq. 11)
        y1 = apply_bidding_function(y0_opt, price_grid, p1)
        r1 = reward_day_ahead(y1, p1)

        # Initial storage after DA stage
        s1 = _compute_storage(y1, S0, storage.efficiency, storage.inflow_mw, H)

        total_r = r1
        y_prev = y1.copy()
        s_prev = s1.copy()

        for t in range(2, T + 1):
            # Prices: current + expected future (martingale → use current)
            remaining = T - t + 1
            prices_t = np.vstack([
                id_paths[t - 1][None, :],          # current intraday price
                np.tile(id_paths[t - 1], (remaining - 1, 1)),  # expected = current
            ])
            y_t, s_t, r_t = _solve_lookahead(
                y_prev, s_prev, prices_t, b_all, storage, market, t
            )
            total_r += r_t
            y_prev = y_t
            s_prev = s_t

        profits[n] = total_r

    return _stats(profits)


# ── Sequential bidding simulation ──────────────────────────────────────────

def solve_sequential_da(
    da_model: DayAheadModel,
    storage: StorageParams,
    market: MarketParams,
    n_scenarios: int = 200,
    seed: int = 0,
) -> np.ndarray:
    """
    Solve the sequential DA stage (eq. 28): max E[R_1(x_1, ξ̃_1)].

    Returns a flat bidding function y0 (H, Z+1) that maximises expected
    DA profit only, ignoring future intraday opportunities.
    """
    H = market.H
    y_bar = storage.power_mw
    p1_samples = da_model.sample_prices(n_scenarios)   # (n, H)

    best_q, best_obj = 0.0, -np.inf
    for q in np.linspace(-y_bar, y_bar, 51):
        y1 = np.full(H, q)
        r = float(-(p1_samples @ y1).mean())
        if r > best_obj:
            best_obj, best_q = r, q

    y0 = np.zeros((H, market.Z + 1))
    y0[:, 0] = best_q
    return y0


def simulate_sequential_policy(
    da_model: DayAheadModel,
    id_model: IntradayModel,
    storage: StorageParams,
    market: MarketParams,
    n_sim: int,
    seed: int = 0,
) -> dict:
    """Simulate sequential bidding strategy out-of-sample (eqs. 28–29)."""
    T = market.T
    H = market.H
    b_all = price_impact_slopes(market)
    price_grid = np.array(market.price_grid())
    y0_seq = solve_sequential_da(da_model, storage, market, seed=seed)
    profits = np.zeros(n_sim)
    S0 = storage.initial_soc

    for n in range(n_sim):
        p1 = da_model.sample_prices(1)[0]
        id_paths = id_model.simulate_paths(p1, 1, T - 1)[0]

        y1 = apply_bidding_function(y0_seq, price_grid, p1)
        r1 = reward_day_ahead(y1, p1)
        s1 = _compute_storage(y1, S0, storage.efficiency, storage.inflow_mw, H)

        total_r = r1
        y_prev = y1.copy()
        s_prev = s1.copy()

        for t in range(2, T + 1):
            # Greedy: only current price, no lookahead (eq. 29)
            prices_t = id_paths[t - 1][None, :]
            y_t, s_t, r_t = _solve_lookahead(
                y_prev, s_prev, prices_t, b_all, storage, market, t
            )
            total_r += r_t
            y_prev = y_t
            s_prev = s_t

        profits[n] = total_r

    return _stats(profits)


def simulate_intraday_only(
    da_model: DayAheadModel,
    id_model: IntradayModel,
    storage: StorageParams,
    market: MarketParams,
    n_sim: int,
    seed: int = 0,
) -> dict:
    """
    Simulate pure intraday strategy (Remark 2): skip DA market.

    Sets x̃_1 = 0 (zero DA position) and proceeds with greedy intraday.
    """
    T = market.T
    H = market.H
    b_all = price_impact_slopes(market)
    profits = np.zeros(n_sim)
    S0 = storage.initial_soc

    for n in range(n_sim):
        p1 = da_model.sample_prices(1)[0]
        id_paths = id_model.simulate_paths(p1, 1, T - 1)[0]

        y_prev = np.zeros(H)
        s_prev = np.full(H, S0)
        total_r = 0.0

        for t in range(2, T + 1):
            prices_t = id_paths[t - 1][None, :]
            y_t, s_t, r_t = _solve_lookahead(
                y_prev, s_prev, prices_t, b_all, storage, market, t
            )
            total_r += r_t
            y_prev = y_t
            s_prev = s_t

        profits[n] = total_r

    return _stats(profits)


# ── Helpers ────────────────────────────────────────────────────────────────

def _compute_storage(
    y: np.ndarray, S0: float, eta: float, inflow: float, H: int
) -> np.ndarray:
    """Compute projected storage levels given absolute positions y."""
    s = np.empty(H)
    for h in range(H):
        s_prev = S0 if h == 0 else s[h - 1]
        yp = max(y[h], 0.0)
        yn = max(-y[h], 0.0)
        s[h] = s_prev - yp + eta * yn + inflow
    return s


def _stats(profits: np.ndarray) -> dict:
    n = len(profits)
    return {
        "profits": profits,
        "mean_profit": float(profits.mean()),
        "std_profit": float(profits.std()),
        "se_profit": float(profits.std() / np.sqrt(n)),
    }
