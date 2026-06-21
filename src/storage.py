"""
Storage model: bidding functions, feasible sets, reward functions.

Implements eqs. (11)–(14) from Löhndorf & Wozabal (2022).
"""

from __future__ import annotations

import numpy as np

from params import StorageParams, MarketParams
from price_model import tradeable_hours


# ── Bidding function (eq. 11) ──────────────────────────────────────────────

def apply_bidding_function(
    y0: np.ndarray,
    price_grid: np.ndarray,
    p1: np.ndarray,
) -> np.ndarray:
    """
    Map day-ahead clearing prices p1 through the piecewise-linear bidding
    function to realised positions y1 (eq. 11).

    Parameters
    ----------
    y0 : (H, Z+1) — bid quantities at Z+1 breakpoints for each hour h.
         y0[:, 0] is the base quantity (y_{0h0}); y0[:, z] for z=1..Z are
         the quantities at each price segment.
         Monotonicity constraint: y0[h, z-1] >= y0[h, z].
    price_grid : (Z,) — price breakpoints g_{hz} (same for all hours here).
    p1 : (H,) — realised day-ahead clearing prices.

    Returns
    -------
    y1 : (H,) — realised positions after day-ahead clearing.
    """
    H, Z1 = y0.shape
    Z = Z1 - 1
    assert len(price_grid) == Z, f"price_grid length {len(price_grid)} != Z={Z}"
    assert len(p1) == H

    y1 = y0[:, 0].copy()
    for z in range(Z):
        accept = (p1 >= price_grid[z]).astype(float)   # H(P_{1h} - g_{hz})
        y1 += accept * (y0[:, z + 1] - y0[:, z])
    return y1


def check_bidding_monotonicity(y0: np.ndarray) -> bool:
    """Return True iff y0 satisfies the monotonicity constraint y_{z-1} >= y_z."""
    return bool(np.all(np.diff(y0, axis=1) <= 0))


# ── Reward functions (eqs. 13–14) ─────────────────────────────────────────

def reward_day_ahead(y1: np.ndarray, p1: np.ndarray) -> float:
    """
    Day-ahead reward R_1 = -<P_1, y_1> (eq. 13).

    Negative of the cost of buying y1 MWh at price p1.
    Positive when y1 < 0 (selling) at high prices.
    """
    return float(-np.dot(p1, y1))


def reward_intraday(
    y_prev: np.ndarray,
    y_curr: np.ndarray,
    p: np.ndarray,
    b: np.ndarray,
    hours: np.ndarray,
) -> float:
    """
    Intraday reward R_t for a single stage t (eq. 14).

    R_t = Σ_{h∈H_t} (P_{th} - b_{th}*(y_{t-1,h} - y_{th})) * (y_{t-1,h} - y_{th})

    The term (y_{t-1,h} - y_{th}) is the volume sold (positive = sell).
    Price impact b_{th} > 0 reduces the execution price.

    Parameters
    ----------
    y_prev : full position vector from previous stage (shape H)
    y_curr : full position vector at current stage (shape H)
    p : intraday prices at current stage (shape H)
    b : price impact slopes at current stage (shape H)
    hours : 0-indexed tradeable delivery hours H_t
    """
    vol = y_prev[hours] - y_curr[hours]            # volume sold per hour
    exec_price = p[hours] - b[hours] * vol          # price net of impact
    return float(np.dot(exec_price, vol))


# ── Storage balance and feasibility (eq. 12) ──────────────────────────────

def storage_balance(
    y: np.ndarray,
    s_prev: float,
    eta: float,
) -> float:
    """
    Compute end-of-period storage level given position change y and
    previous storage level s_prev.

    s_new = s_prev - η * y^- - y^+
    where y^- = min(y, 0) (withdrawal, negative), y^+ = max(y, 0) (injection).
    Positive y means buying (injecting), negative y means selling (withdrawing).
    """
    y_plus = max(y, 0.0)
    y_minus = min(y, 0.0)
    return s_prev - eta * y_minus - y_plus


def compute_projected_storage(
    y: np.ndarray,
    s0: float,
    eta: float,
    hours: np.ndarray,
) -> np.ndarray:
    """
    Compute projected storage levels s_{th} for all tradeable hours.

    Starting from s0, applies storage_balance sequentially for each hour.
    Returns s of shape len(hours).
    """
    s = np.empty(len(hours))
    s_cur = s0
    for i, h in enumerate(hours):
        delta_y = y[h]   # net position change for delivery hour h
        s_cur = storage_balance(delta_y, s_cur, eta)
        s[i] = s_cur
    return s


def is_feasible(
    y: np.ndarray,
    s: np.ndarray,
    storage: StorageParams,
    hours: np.ndarray,
) -> bool:
    """Check that a position/storage vector satisfies all constraints (eq. 12)."""
    y_bar = storage.power_mw
    s_bar = storage.energy_mwh

    # Position limits
    if np.any(y[hours] < -y_bar) or np.any(y[hours] > y_bar):
        return False
    # Storage content limits
    if np.any(s < 0) or np.any(s > s_bar):
        return False
    return True


# ── Initial feasible bidding functions ────────────────────────────────────

def zero_bidding_function(H: int, Z: int) -> np.ndarray:
    """Return a zero bidding function (no participation in DA market)."""
    return np.zeros((H, Z + 1))


def flat_bidding_function(
    q: float, H: int, Z: int
) -> np.ndarray:
    """
    Return a flat bidding function: buy q MWh unconditionally for all hours.

    This corresponds to a market order (price-independent bid).
    """
    y0 = np.zeros((H, Z + 1))
    y0[:, 0] = q
    return y0
