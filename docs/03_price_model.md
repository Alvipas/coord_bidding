# §4 Day-Ahead and Intraday Price Model

## 4.1 Day-Ahead Model (eq. 15)

The day-ahead price P_{1,d,h} for day d and hour h is modelled via time-series regression to remove trend and seasonality:

$$P_{1,d,h} = \beta^{(1)}_{0h} + \sum_{j=0}^{\lfloor d/7 \rfloor} \beta^{(2)}_{jh} \mathbf{1}_{\{7(j+1),\ldots,7(j+1)\}}(d) \cdot d + \sum_{j=1}^{7} \beta^{(3)}_{jh} \mathbf{1}_{\{j\}}(d \bmod 7 + 1) + \varepsilon^D_{dh} \tag{15}$$

where:
- β^(1)_{0h}: intercept for hour h
- β^(2)_{jh}: local linear trend coefficient during week j
- β^(3)_{jh}: day-of-week dummy coefficients (j = 1 = Monday, …, 7 = Sunday; bank holidays treated as Sundays)
- ε^D_{dh}: model residuals (empirical distribution used for scenario generation)

**Data:** EPEX SPOT hourly DA prices, October 1, 2015 – September 30, 2018. Separate models per hour h = 1, …, 24. MAE ≈ EUR 5.56/MWh.

The empirical distribution of centered residuals ε̃^D_{dh} provides the atoms used to build scenario trees (see §5).

## 4.2 Intraday Model (eq. 16–17)

Intraday prices for each hourly product h evolve as an arithmetic random walk without drift:

$$P_{th} = P_{t-1,h} + \varepsilon^I_{th}, \quad t = 2, \ldots, T, \quad h \in \mathcal{H}_t \tag{16}$$

with initial state P_{1h} (the realized DA price). The random walk hypothesis is not rejected by the augmented Dickey-Fuller test (α = 0.1 in 77% of series).

**Innovations (centered residuals, eq. 17):**

$$\tilde{\varepsilon}^I_{t,d,h} = (P_{t,1,d,h} - P_{t-1,1,d,h}) - M^{-1} \sum_{d'=1}^{M} (P_{t-1,d',h} - P_{t,d',h}) \tag{17}$$

Each atom is assigned probability M^{-1}. The centering enforces the martingale property: E[P_{th} | F_{t-1}] = P_{t-1,h}. Separate empirical distributions are fitted for summer (Q2–Q3) and winter (Q1, Q4).

## 4.3 Price Impact Model (eq. 18)

The price impact slope b_{tdh} (EUR/MWh per MWh traded) for product h at stage t on day d is estimated from tick-level EPEX order book data (M = 487 trading days, October 2015 – September 2017). Cumulative volume vs. price is fitted by linear regression per (t, d, h).

The log-linear regression model (eq. 18):

$$\log b_{t,d,h} = \beta_{0t} + \beta_{1t} h + \varepsilon^s_t, \quad j = 1, \ldots, T, \quad t = 2, \ldots, T, \quad h \in \mathcal{H}_t \tag{18}$$

where h is the delivery hour, β_{0t} and β_{1t} are stage-specific coefficients, and ε^s_t captures residual variation.

The model captures the empirically observed phenomenon that price impact **increases as delivery approaches** (time-to-maturity effect). Example: the product delivering at 1200 h has an estimated impact of ≈ 1.47 EUR/MWh per MWh if traded 21 hours ahead of delivery.

**Implementation note:** We use stage-averaged coefficients β_0, β_1 (averaged over t) as defaults for the demo. The full model fits one (β_{0t}, β_{1t}) per stage.

---

## Notation Summary

| Symbol | Meaning |
|---|---|
| P_{1,d,h} | Day-ahead price for day d, hour h |
| β^(1)_{0h} | Intercept in DA regression for hour h |
| β^(2)_{jh} | Local linear trend in DA regression for week j, hour h |
| β^(3)_{jh} | Day-of-week dummy for DA regression |
| ε^D_{dh} | DA regression residual |
| ε̃^D_{dh} | Centered DA residual (used for scenario atoms) |
| P_{th} | Intraday price for product h at stage t |
| ε^I_{th} | Intraday price innovation at stage t for hour h |
| ε̃^I_{t,d,h} | Centered intraday innovation for day d |
| M | Number of historical trading days |
| b_{tdh} | Price impact slope (EUR/MWh²) for product h at stage t, day d |
| β_{0t}, β_{1t} | Log-linear impact regression coefficients at stage t |
