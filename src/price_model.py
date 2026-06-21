"""
Price model for Löhndorf & Wozabal (2022).

Day-ahead (DA): time-series regression (eq. 15) + empirical residuals.
Intraday (ID): martingale random walk (eqs. 16–17) with centered residuals.
Price impact: log-linear in time-to-maturity (eq. 18).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field

from params import MarketParams, PRICE_IMPACT_BETA0, PRICE_IMPACT_BETA1


@dataclass
class DayAheadModel:
    """
    Stylized day-ahead price model for simulation without real data.

    In the paper (eq. 15) a full time-series regression with trend and
    day-of-week dummies is fitted to EPEX SPOT data.  Here we parameterise
    a synthetic baseline price curve and residual distribution that
    reproduces the rough shape described in the paper (Fig. 1).
    """

    # Hourly baseline prices (EUR/MWh) for H = 24 hours, 0-indexed
    baseline: np.ndarray = field(
        default_factory=lambda: np.array([
            25, 22, 21, 20, 21, 24, 32, 42, 48, 50, 48, 46,
            44, 43, 44, 46, 50, 54, 52, 48, 42, 36, 30, 27,
        ], dtype=float)
    )
    # Standard deviation of residuals per hour (EUR/MWh)
    residual_std: np.ndarray = field(
        default_factory=lambda: np.full(24, 8.0)
    )
    rng: np.random.Generator = field(
        default_factory=lambda: np.random.default_rng(0)
    )

    def sample_residuals(self, n: int) -> np.ndarray:
        """Draw n independent residual vectors of shape (n, H)."""
        return self.rng.normal(0, self.residual_std, size=(n, len(self.baseline)))

    def sample_prices(self, n: int) -> np.ndarray:
        """Return n day-ahead price vectors of shape (n, H)."""
        eps = self.sample_residuals(n)
        return self.baseline[None, :] + eps

    @classmethod
    def fit_from_data(
        cls, prices: np.ndarray, rng: np.random.Generator | None = None
    ) -> "DayAheadModel":
        """
        Fit baseline and residual std from historical data.

        prices: shape (n_days, 24) — one row per trading day.
        Implements the centred-residual approach of eq. (17) without the
        full trend/seasonality regression (suitable when data are already
        de-trended or for approximate use).
        """
        baseline = prices.mean(axis=0)
        residuals = prices - baseline
        residual_std = residuals.std(axis=0)
        return cls(
            baseline=baseline,
            residual_std=residual_std,
            rng=rng or np.random.default_rng(0),
        )


@dataclass
class IntradayModel:
    """
    Intraday price model: arithmetic random walk without drift (eq. 16–17).

    For each hourly product h ∈ H_t, the intraday price follows
        P_{th} = P_{t-1,h} + ε^I_{th}
    where ε^I_{th} are drawn from centred empirical distributions.

    Per the paper, separate distributions are fitted for summer and winter.
    Here we use a single Gaussian with hour-specific standard deviation.
    """

    H: int = 24
    # Standard deviation of hourly innovation per hour (EUR/MWh)
    innovation_std: np.ndarray = field(
        default_factory=lambda: np.full(24, 3.5)
    )
    rng: np.random.Generator = field(
        default_factory=lambda: np.random.default_rng(0)
    )

    def sample_innovations(self, n: int, T: int) -> np.ndarray:
        """
        Sample innovation array of shape (n, T, H).

        Returns centred innovations ε̃^I_{t,n,h} for t = 2, …, T+1.
        Each draw is centred across the n samples to enforce the martingale
        property (eq. 17): E[ε̃^I] = 0.
        """
        raw = self.rng.normal(0, self.innovation_std, size=(n, T, self.H))
        # Centre per (t, h) slice to enforce zero mean (martingale)
        raw -= raw.mean(axis=0, keepdims=True)
        return raw

    def simulate_paths(
        self, p1: np.ndarray, n: int, T: int
    ) -> np.ndarray:
        """
        Simulate n intraday price paths starting from day-ahead prices p1.

        p1: shape (H,) — realised DA prices (initial state of intraday process).
        Returns: shape (n, T+1, H) — price paths including t=1 (DA prices).
        """
        eps = self.sample_innovations(n, T)   # (n, T, H)
        paths = np.empty((n, T + 1, self.H))
        paths[:, 0, :] = p1[None, :]         # t=1: start from DA prices
        for t in range(T):
            paths[:, t + 1, :] = paths[:, t, :] + eps[:, t, :]
        return paths

    @classmethod
    def fit_from_data(
        cls, intraday_prices: np.ndarray, rng: np.random.Generator | None = None
    ) -> "IntradayModel":
        """
        Fit from historical intraday price data.

        intraday_prices: shape (n_days, T, H) — one matrix per trading day.
        Computes centred innovations per eq. (17).
        """
        diffs = np.diff(intraday_prices, axis=1)   # (n_days, T-1, H)
        # Centre across days (eq. 17 centering removes mean)
        centred = diffs - diffs.mean(axis=0, keepdims=True)
        innovation_std = centred.std(axis=(0, 1))  # std per hour h
        H = intraday_prices.shape[2]
        return cls(H=H, innovation_std=innovation_std, rng=rng or np.random.default_rng(0))


def price_impact_slopes(
    market: MarketParams,
    beta0: float = PRICE_IMPACT_BETA0,
    beta1: float = PRICE_IMPACT_BETA1,
) -> np.ndarray:
    """
    Compute price impact slopes b_{th} for all stages t and hours h (eq. 18).

    log b_{tdh} = beta0_t + beta1_t * h   (using stage-averaged coefficients)

    Returns array of shape (T+1, H) with b values in EUR/MWh².
    b_{th} = 0 for t < 2 (no intraday trading before stage 2).
    """
    T, H = market.T, market.H
    b = np.zeros((T + 1, H))
    hours = np.arange(1, H + 1, dtype=float)
    for t in range(2, T + 1):
        log_b = beta0 + beta1 * hours
        b[t] = np.exp(log_b)
    return b


def tradeable_hours(t: int, H: int = 24, T: int = 34) -> np.ndarray:
    """
    Return array of 0-indexed delivery hours tradeable at stage t.

    H_t = {1 + max(t-9, 0), ..., H}  (paper §3.3.1, 1-indexed)
    Converted here to 0-indexed: {max(t-9, 0), ..., H-1}.
    """
    first = max(t - 9, 0)
    return np.arange(first, H)
