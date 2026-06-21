# coord_bidding

Implementation of:

> Nils Löhndorf, David Wozabal (2022). **The Value of Coordination in Multimarket Bidding of Grid Energy Storage.** *Operations Research*. https://doi.org/10.1287/opre.2021.2247

## What this repo contains

| Directory | Contents |
|---|---|
| `docs/` | Rigorous markdown documentation of each paper section |
| `src/` | Pure Python modules (no framework dependencies) |
| `notebooks/` | One Jupyter notebook per topic, independently runnable |
| `prompts/` | Prompt template used to generate this repo |

## Quick start

See [ENVIRONMENT.md](ENVIRONMENT.md) for full setup instructions.

```bash
uv sync
uv run jupyter lab notebooks/
```

## Directory structure

```
coord_bidding/
├── docs/
│   ├── 01_stylized_model.md
│   ├── 02_multistage_stochastic_program.md
│   ├── 03_price_model.md
│   ├── 04_solution_method.md
│   └── 05_numerical_results.md
├── src/
│   ├── params.py
│   ├── price_model.py
│   ├── storage.py
│   ├── scenario_tree.py
│   ├── stochastic_program.py
│   ├── reoptimization.py
│   └── information_relaxation.py
├── notebooks/
│   ├── 01_price_model.ipynb
│   ├── 02_scenario_tree.ipynb
│   ├── 03_stylized_model.ipynb
│   ├── 04_lower_bound.ipynb
│   └── 05_case_study.ipynb
├── pyproject.toml
├── uv.lock
├── ENVIRONMENT.md
└── README.md
```

## Paper overview

A storage owner participates in a multisettlement electricity market with:
- A **day-ahead auction** (price-taker, bids at t = 0 via piecewise-linear bidding functions)
- A **continuous intraday market** (price-setter with linear impact, hourly reoptimization at t = 2, …, T = 34)

The paper shows that coordinated bidding (which anticipates intraday opportunities when setting day-ahead bids) outperforms sequential bidding by 8–29% for flexible assets, and proposes:

1. A scenario tree lower bound (Algorithm 1, Wasserstein k-means)
2. A reoptimization heuristic (rolling horizon policy)
3. An information relaxation upper bound with optimal bilinear penalties
