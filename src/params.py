"""Parameter dataclasses for Löhndorf & Wozabal (2022)."""

from dataclasses import dataclass, field


@dataclass
class StorageParams:
    """Physical storage parameters (§3.2)."""

    power_mw: float       # ȳ: max injection/withdrawal rate (MW)
    energy_mwh: float     # s̄: max storage content (MWh)
    efficiency: float     # η: round-trip efficiency ∈ (0, 1]
    initial_soc: float    # S_0: initial (and required final) storage level (MWh)
    inflow_mw: float = 0.0  # deterministic inflow for reservoir assets (MW)

    def __post_init__(self):
        if not (0 < self.efficiency <= 1):
            raise ValueError(f"efficiency must be in (0, 1], got {self.efficiency}")
        if self.power_mw <= 0:
            raise ValueError(f"power_mw must be positive, got {self.power_mw}")
        if self.energy_mwh <= 0:
            raise ValueError(f"energy_mwh must be positive, got {self.energy_mwh}")
        if not (0 <= self.initial_soc <= self.energy_mwh):
            raise ValueError(
                f"initial_soc {self.initial_soc} outside [0, {self.energy_mwh}]"
            )


@dataclass
class MarketParams:
    """Market and bidding function parameters (§3)."""

    H: int = 24          # number of hourly delivery products
    Z: int = 3           # number of price breakpoints in bidding function
    T: int = 34          # number of intraday stages (stages 0..T, total T+1=35)

    # Day-ahead price grid (EUR/MWh) for bidding function breakpoints
    # Default: 7 equally spaced points across a typical price range
    price_grid_low: float = 10.0
    price_grid_high: float = 90.0

    def price_grid(self) -> list[float]:
        """Return Z price breakpoints for the bidding function."""
        import numpy as np
        return list(np.linspace(self.price_grid_low, self.price_grid_high, self.Z))


@dataclass
class NumericalParams:
    """Numerical/computational parameters (§5–6)."""

    L_T: int = 300        # number of terminal nodes in scenario tree (paper: 10,000)
    n_samples: int = 200  # sample size N for tree construction
    n_sim: int = 500      # number of out-of-sample simulation paths
    seed: int = 42


# ── Pre-configured case-study assets (§6) ──────────────────────────────────

PUMPED_HYDRO = StorageParams(
    power_mw=1000.0,
    energy_mwh=8000.0,
    efficiency=0.75,
    initial_soc=2000.0,
)

BATTERY = StorageParams(
    power_mw=10.0,
    energy_mwh=10.0,
    efficiency=0.95,
    initial_soc=0.0,
)

RESERVOIR = StorageParams(
    power_mw=100.0,
    energy_mwh=1e9,      # effectively unlimited reservoir
    efficiency=1.0,
    initial_soc=0.0,     # profit driven by inflow, not SOC
    inflow_mw=50.0,
)

# ── Price impact defaults (paper §4.3, from empirical fit) ──────────────────
# log b_{tdh} = beta0_t + beta1_t * h
# Using stage-averaged values as a simplification for the demo.
PRICE_IMPACT_BETA0: float = -6.0   # intercept of log-linear impact model
PRICE_IMPACT_BETA1: float = 0.05   # slope in delivery hour h
