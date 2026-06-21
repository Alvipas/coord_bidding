# §2 The Value of Coordinated Bidding — Stylized Model

## Setting

Two time periods t ∈ {1, 2}. Storage owner is:
- **Price-taker** in the day-ahead (DA) market
- **Price-setter** in the intraday (ID) market (linear price impact)

Storage has unit energy and power capacity. Day-ahead bids q_t^D > 0 for t ∈ {1, 2} are submitted at t = 0 and are symmetric: q_1^D = -q_2^D (buy then sell or vice versa).

Intraday trade q_t^I (t ∈ {1, 2}): positive = buy. Convention: buying leads to positive q^D and q^I.

### Price processes

- P_t^D ◁ F_1: day-ahead price for period t, revealed at t = 1
- P_t^I ◁ F_t: intraday price for period t, revealed at t = t

**Martingale assumption:**

$$\mathbb{E}[P_s^I | \mathcal{F}_t] = \mathbb{E}[P_s^D | \mathcal{F}_t], \quad \forall s = 1,2, \;\; \forall t = 0,1,2 \tag{martingale}$$

### Price impact

The intraday volume q_t^I traded at time t moves the execution price linearly:

$$\text{execution price} = P_t^I + \beta q_t^I, \quad \beta \in [0, \infty)$$

where β = 0 means a perfectly liquid market (no price impact).

### Trading value

After the DA auction clears, the value of buying q = q_1^I = −q_2^I on the intraday market in period t = 1 and selling it in t = 2 (given we hold a max capacity q̄ for intraday):

$$v(q) = -(P_1^I + \beta q)q + \mathbb{E}[(P_2^I - \beta q)q | \mathcal{F}_1]$$
$$= q(\mathbb{E}[P_2^I | \mathcal{F}_1] - P_1^I) - 2\beta q^2$$

Maximization yields (eq. 1):

$$q^* = \frac{1}{4\beta}(\mathbb{E}[P_2^I | \mathcal{F}_1] - P_1^I)$$

$$v(q^*) = \frac{1}{8\beta}(\mathbb{E}[P_2^I | \mathcal{F}_1] - P_1^I)^2 \tag{1}$$

### Conditional intraday value at t = 0

Given maximum intraday capacity q̄, the conditional value of intraday trading in period t = 0 (eq. 2):

$$V_1^I(\bar{q}) = \begin{cases}
\frac{1}{8\beta}(\mathbb{E}[P_2^I | \mathcal{F}_1] - P_1^I)^2 & \text{if } \mathbb{E}[P_2^I | \mathcal{F}_1] - P_1^I < 4\beta\bar{q} \\
\bar{q}(\mathbb{E}[P_2^I | \mathcal{F}_1] - P_1^I - 2\beta\bar{q}) & \text{otherwise}
\end{cases} \tag{2}$$

The lower bound on the value of intraday trading at t = 0 when q̄ is available (eq. 4):

$$V_0^I(\bar{q}) \geq \mathbb{P}(P_1^I < P_2^D)\bar{q}(\mathbb{E}[P_2^I - P_1^I | P_1^I < P_2^D] - 2\beta\bar{q}) \tag{4}$$

Value of day-ahead trading with fraction (1 − q̄) allocated (eq. 5):

$$V_0^D(1-\bar{q}) = (1-\bar{q})\mathbb{E}[P_2^D - P_1^D] \tag{5}$$

Optimal intraday allocation (lower bound) (eq. 6):

$$q_* = \frac{1}{4\beta}\left(\mathbb{E}[P_2^I - P_1^I | P_1^I < P_2^D] - \frac{\mathbb{E}[P_2^D - P_1^D]}{\mathbb{P}(P_1^I < P_2^D)}\right) \tag{6}$$

---

## Propositions

### Proposition 1 (market orders, no price impact on DA)

If DA bids are market orders and condition (eq. 3) holds:

$$\mathbb{P}(P_1^I > P_2^I | P_1^I \geq \mathbb{E}[P_2^I | \mathcal{F}_1]) > 0 \tag{3}$$

then:

1. It is **never** optimal to allocate all capacity to the DA market.
2. For β ∈ [0, β̃], it is optimal to reserve **all** capacity for the intraday market and not participate in DA.

The threshold (eq. 6):

$$\tilde{\beta} = -\frac{\mathbb{P}(P_1^I \geq P_2^D)}{4 \cdot \mathbb{P}(P_1^I < P_2^D)} \mathbb{E}[P_2^I - P_1^I | P_1^I \geq P_2^D]$$

### Proposition 2 (bidding functions; jointly normal prices)

If condition (eq. 7) holds:

$$\mathbb{E}[((\mathbb{E}[P_2^I | P_1^I] - P_1^I)\mathbf{1}_{B'}] > \mathbb{E}[(\mathbb{E}[P_2^D | P_1^D] - P_1^D)\mathbf{1}_{B^D}] \tag{7}$$

and DA bids are arbitrary functions of price, Proposition 1 remains valid.

If additionally (P_1^D, P_2^D) and (P_1^I, P_2^I) are jointly normal with equal means and ID variance > DA variance, then (7) holds, and the expected profit (eq. 9):

$$\Pi(P_1, P_2, q) = q\left(\Phi(\nu)(\mathbb{E}[P_2] - \mathbb{E}[P_1]) + \left(1 - \rho\frac{\sigma_2}{\sigma_1}\right)\phi(\nu)\sigma_1\right) \tag{9}$$

where $\nu = \frac{v - \mathbb{E}[P_1]}{\sigma_1} = \frac{\mathbb{E}[P_2] - \mathbb{E}[P_1]}{\sigma_1 - \rho\sigma_2}$ and φ, Φ are the standard normal density/CDF.

---

## Notation Summary

| Symbol | Meaning |
|---|---|
| q_t^D | Day-ahead bid for period t |
| q_t^I | Intraday trade for period t |
| P_t^D | Day-ahead price for period t (◁ F_1) |
| P_t^I | Intraday price for period t (◁ F_t) |
| β | Linear price impact coefficient |
| q̄ | Maximum storage capacity available for intraday |
| β̃ | Price-response threshold: below it, fully allocate to intraday |
| v(q) | Value of intraday round-trip trade of size q |
| V_1^I(q̄) | Conditional value of intraday trading at t = 1 |
| φ, Φ | Standard normal density and CDF |
| σ_1, σ_2 | Std devs of ID prices P_1^I, P_2^I |
| ρ | Correlation of P_1^I and P_2^I |
