# §3 Multistage Stochastic Program of Coordinated Bidding

## Timeline

| Stage | Clock | Event |
|---|---|---|
| t = 0 | 1200 | Submit piecewise-linear DA bidding functions for all H = 24 hours |
| t = 1 | 1245 | DA prices P_1 realize; positions y_1 determined by bidding function |
| t = 2 | 1500 | ID trading opens; stage t = 2 corresponds to 1500 h |
| t = 3, …, T | 1600, …, 2300 | Hourly ID reoptimization until T = 34 (2200 h) |

Total stages: T = 34, so t ∈ {0, 1, …, 34} → 35 stages.

## Sets

- **H = 24**: total hourly delivery products (hours 1–24 of the next day)
- **H_t = {1 + max(t − 9, 0), …, 24}**: set of delivery hours tradeable at stage t
  - At t = 0, 1: H_t = {1, …, 24} (all 24 hours)
  - At t = 2 (1500 h): H_2 = {1, …, 24} minus already-delivered hours
  - Products leave H_t one by one as delivery approaches
- **[Z]**: set {1, …, Z} of breakpoints in the bidding function (paper uses Z = 3)

## Decision Variables

- **y_{th} ∈ ℝ**: position (MWh) held in period t for delivery hour h; positive = long
- **y_t ∈ ℝ^{|H_t|}**: vector of positions at stage t
- **s_{th} ∈ ℝ**: projected storage level at end of period t if all open positions y_{th} were physically dispatched
- **s_t ∈ ℝ^{|H_t|}**: vector of projected storage levels at stage t
- **x_t = (y_t, s_t) ∈ ℝ^{n_t}**: full state-action vector at stage t
- **y_{0h0}, y_{0h1}, …, y_{0hZ} ∈ ℝ**: bid quantities at the Z breakpoints of bidding function for hour h

Indexing convention: y_{th} is the t-th element of y_t associated with delivery hour h; for example y_{2,10} is the position at t = 2 for the product delivering at 0900–1000.

## Problem Formulation (eq. 10)

$$\max_{x} \; \mathbb{E}\left[\sum_{t=0}^{T} R_t(x_t, \xi^t)\right]$$

$$\text{s.t.} \quad x_t \in \mathcal{X}_t(x^{t-1}), \quad x_t \triangleleft \mathcal{F}_t, \quad \forall t \in \{0, \ldots, T\}, \text{ a.s.} \tag{10}$$

where:
- ξ = (ξ_0, …, ξ_T) is the stochastic price process with ξ_t : Ω → ℝ^{d_t}
- R_t(·, ·) are the immediate reward functions
- X_t(·) ⊆ ℝ^{n_t} are the feasible sets
- x_t ◁ F_t denotes measurability (nonanticipativity)

Because the feasible sets X_t depend only on x_t and not on the full history x^{t−1}, and R_t depends only on ξ_t (not past prices), the problem is Markovian.

## Bidding Function (t = 0, eq. 11)

At t = 0 a piecewise-linear bidding function in Z = 3 price segments is submitted for each hour h. The realized position after DA price P_{1h} clears is:

$$y_{1h} = y_{0h0} + \sum_{z=1}^{Z} H(P_{1h} - g_{hz})(y_{0hz} - y_{0h,z-1}), \quad \forall h \in [24] \tag{11}$$

where H(·) is the Heaviside function (indicator of [0, ∞)) and g_{hz} are Z price grid points.

**Feasible set at t = 0** (enforces monotonicity of bidding function):

$$\mathcal{X}_0 = \{x_0 = (y_0, s_0) \mid y_{0h,z-1} \geq y_{0hz}, \; \forall h \in [24], z \in [Z], \; s_{0h} = S_0, \; \forall h \in [24]\}$$

**Feasible set at t = 1** (positions set by bidding function clearing):

$$\mathcal{X}_1(x_0) = \left\{x_1 = (y_1, s_1) \;\middle|\; \begin{array}{l} y_{1h} = y_{0h0} + \sum_{z=1}^{Z} H(P_{1h} - g_{hz})(y_{0hz} - y_{0h,z-1}) \\[4pt] y_{0h,z-1} \geq y_{0hz}, \; \forall h, z \\[4pt] s_{1h} = s_{0h} + \sum_{k=1}^{h} y_{1k}, \; \forall h \end{array} \right\}$$

## Storage Feasibility (t ≥ 2, eq. 12)

Storage parameters:
- η ∈ (0, 1]: round-trip efficiency
- ȳ > 0: maximum injection/withdrawal rate (MW)
- s̄ > 0: maximum storage content (MWh)
- S_0: initial storage level

Defining y_{th}^− = min(y_{th}, 0) (withdrawals) and y_{th}^+ = max(y_{th}, 0) (injections):

$$\mathcal{X}_t(x_{t-1}) = \left\{(y_t, s_t) \;\middle|\; \begin{array}{l}
s_{th} = s_{t,h-1} - \eta y_{th}^- - y_{th}^+, \; \forall h \in \mathcal{H}_t \\[4pt]
s_{th} \in [0, \bar{s}], \; \forall h \in \mathcal{H}_t, \; s_{t,0} = s_{t-1,1} \\[4pt]
s_{tH} = S_0 \\[4pt]
y_{th} \in [-\bar{y}, \bar{y}], \; \forall h \in \mathcal{H}_t
\end{array} \right\} \tag{12}$$

The forward-looking storage balance constraint s_{tH} = S_0 ensures the storage ends the day at its initial level, which gives the problem relatively complete recourse.

## Reward Functions

**Day-ahead reward at t = 1** (eq. 13): negative of cost of buying y_1 at price P_1

$$R_1(x_1, P_1) = -\langle P_1, y_1 \rangle \tag{13}$$

**Intraday reward at t = 2, …, T** (eq. 14): revenue from net position changes, net of price impact

$$R_t(x_t, P_t) = \sum_{h \in \mathcal{H}_t} (P_{th} - b_{th}(y_{t-1,h} - y_{th}))(y_{t-1,h} - y_{th}), \quad t = 2, \ldots, T \tag{14}$$

where b_{th} > 0 is the price impact slope for product h at stage t. Because of the quadratic price-impact term, the objective is a **convex quadratic program** (concave in x_t for fixed prices).

No reward at t = 0 (bids are submitted before prices are known, so R_0 = 0).

---

## Notation Summary

| Symbol | Meaning |
|---|---|
| T = 34 | Number of intraday stages (35 total stages 0, …, 34) |
| H = 24 | Number of hourly delivery products |
| H_t | Set of tradeable delivery hours at stage t |
| Z = 3 | Number of breakpoints in bidding function |
| g_{hz} | z-th price grid breakpoint for hour h |
| y_{th} | Position (MWh) for delivery hour h at stage t |
| s_{th} | Projected storage level after dispatching through hour h at stage t |
| x_t = (y_t, s_t) | Decision vector at stage t |
| η | Round-trip storage efficiency |
| ȳ | Max injection/withdrawal rate |
| s̄ | Max storage content |
| S_0 | Initial (and final) storage level |
| b_{th} | Price impact slope for product h at stage t |
| R_t | Immediate reward at stage t |
| ξ_t | Random price vector at stage t |
| F_t | Filtration at stage t |
