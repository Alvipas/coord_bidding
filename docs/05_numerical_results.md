# §6 Numerical Results

## Storage Assets (Case Study)

Three storage types on EPEX SPOT (German market), simulated for summer (June 21, 2017) and winter (December 21, 2017):

| Asset | Power (MW) | Energy (MWh) | η | S_0 (MWh) | Notes |
|---|---|---|---|---|---|
| Pumped-hydro | 1,000 | 8,000 | 75% | 2,000 | Large, flexible, high market impact |
| Battery | 10 | 10 | 95% | 0 | Small, fast, low market impact |
| Reservoir | 100 | very large | — | — | Inflow = 50 MW deterministic; no pump |

All problems use Z = 3 breakpoints per bidding function (4 price-quantity pairs per hour).
Solver: FICO Xpress Barrier on 16-core Intel Xeon 6130 @ 2.1 GHz, 256 GB RAM.

## Strategies Compared

| Label | Description |
|---|---|
| SP (LB) | Scenario program objective value (lower bound) |
| RH (LB) | Reoptimization heuristic out-of-sample profits (lower bound policy) |
| IR (UB) | Information relaxation upper bound with bilinear penalties |
| PI (UB) | Perfect information upper bound (clairvoyant solution, A_t = 0) |
| Sequential | Sequential bidding (eqs. 28–29) |
| Intraday-only | Pure intraday (sets x̃_1 = 0 in eq. 28) |

## Table 1 — Effect of Tree Discretization on SP Lower Bound

Objective values (EUR) as function of terminal nodes L_T for each asset/season:

| Storage | Season | L_T=100 | L_T=300 | L_T=1k | L_T=3k | L_T=10k | L_T=30k |
|---|---|---|---|---|---|---|---|
| Pumped-hydro | Summer | 37,279 | 38,836 | 40,456 | 41,334 | 41,965 | 42,131 |
| Pumped-hydro | Winter | 139,728 | 138,293 | 140,094 | 141,391 | 142,153 | 142,308 |
| Battery | Summer | 313 | 317 | 326 | 330 | 334 | 335 |
| Battery | Winter | 430 | 433 | 446 | 459 | 467 | 469 |
| Reservoir | Summer | 48,518 | 48,586 | 48,708 | 48,755 | 48,791 | 48,798 |
| Reservoir | Winter | 68,575 | 68,576 | 68,638 | 68,689 | 68,717 | 68,725 |

Convergence is near at L_T = 10,000 (used as default). Memory limit exceeded at L_T = 100,000.

## Table 2 — Lower and Upper Bounds for Coordinated Bidding

(Estimated from n = 5,000 out-of-sample scenarios)

| Storage | Season | SP (LB) | RH (LB) | IR (UB) | PI (UB) |
|---|---|---|---|---|---|
| Pumped-hydro | Summer | 41,965 | 65,182 (475.7) | 70,241 (522.1) | 127,638 (637.7) |
| Pumped-hydro | Winter | 142,153 | 171,039 (607.8) | 175,894 (682.5) | 281,052 (980.2) |
| Battery | Summer | 334 | 598 (1.8) | 870 (3.4) | 1,792 (3.8) |
| Battery | Winter | 467 | 873 (2.5) | 870 (3.4) | 2,687 (5.7) |
| Reservoir | Summer | 48,791 | 50,327 (53.1) | 50,482 (54.4) | 58,714 (63.5) |
| Reservoir | Winter | 68,717 | 70,298 (113.0) | 70,400 (116.6) | 83,334 (124.6) |

Standard errors in parentheses. IR–RH gap: 0.0%–7.2% (near-optimal policy).

## Table 3 — Out-of-Sample Profits and Trade Volumes

Average profits (EUR) and volumes (MWh) for n = 10,000 simulations:

| Storage | Season | Intraday (profit) | Sequential (profit) | Coordinated (profit) |
|---|---|---|---|---|
| Pumped-hydro | Summer | 38,372 | 50,476 | 65,182 |
| Pumped-hydro | Winter | 94,829 | 155,544 | 171,039 |
| Battery | Summer | 513 | 551 | 598 |
| Battery | Winter | 783 | 806 | 873 |
| Reservoir | Summer | 35,681 | 49,554 | 50,327 |
| Reservoir | Winter | 49,976 | 69,595 | 70,298 |

**Key findings:**
- Coordinated bidding is most valuable for **flexible, high-impact** assets (pumped-hydro: +10–29% over sequential)
- Battery: +8.3–8.5% gain from coordination; intraday-only loses only 10.3–14.2%
- Reservoir: marginal gains from coordination (+1.5–3%) because day-ahead dominates profits
- Coordinated strategy reduces day-ahead volumes (reserves capacity for intraday)
- IR–RH optimality gap: 0.0–7.2%, confirming near-optimality of RH policy

## Figures

| Figure | Content |
|---|---|
| Fig 1 | Time series regression of DA prices: summer and winter day examples |
| Fig 2 | (a) Intraday price deviation from DA; (b) cumulative intraday volume by time-to-maturity |
| Fig 3 | Intraday order book settlements for products at 13:00, 16:00, 19:00 delivery |
| Fig 4 | Log-linear price impact regression by time-to-maturity (6 selected hours) |
| Fig 5 | Historical vs. simulated hour-ahead intraday prices (Q2–Q3 data vs. tree) |
| Fig 6 | Average DA volumes per strategy (±95% CI dispatch bands) — all 3 assets |
| Fig 7 | Heatmaps of intraday trading volume by delivery hour × trade hour |
