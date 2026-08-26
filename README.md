# quantitative-finance-models

[![CI](https://github.com/pavanamthomas/quantitative-finance-models/actions/workflows/ci.yml/badge.svg)](https://github.com/pavanamthomas/quantitative-finance-models/actions)

I keep textbook identities here so I can check them: discounting, bond price and duration, mean–variance algebra, put–call parity, a binomial tree against Black–Scholes, VaR and expected shortfall.

The series in the scripts, tests, and notebook are **simulated**. Nothing is quoted from a market. A correct implementation of a formula does not mean the formula describes a market; that limit is written out in `MODEL_RISK_NOTES.md`. Third-party datasets are not included (`docs/data_policy.md`).

Open work is `ROADMAP.md`. Failures I keep on purpose are `docs/failures_and_corrections.md`.

## What is in the library

| Area | Module | What is implemented |
| --- | --- | --- |
| Time value of money | `qfinmodels.tvm` | Present and future value, discount factors, level annuities, NPV, IRR |
| Fixed income | `qfinmodels.fixed_income` | Bond price and yield, Macaulay and modified duration, convexity, duration–convexity price approximation |
| Portfolios | `qfinmodels.portfolio` | Means, covariances, portfolio variance, diversification comparison, global-minimum-variance weights, efficient-frontier coordinates |
| CAPM / factor illustration | `qfinmodels.capm` | OLS beta on simulated excess returns, security-market-line coordinates |
| Derivatives | `qfinmodels.derivatives` | Forward and option payoffs, put–call parity, Cox–Ross–Rubinstein binomial prices, Black–Scholes |
| Risk | `qfinmodels.risk` | Historical VaR, parametric VaR, expected shortfall (CVaR), scenario P&L, stress tables |
| Volatility | `qfinmodels.volatility` | Realized volatility, rolling volatility, Gaussian GARCH(1,1) by quasi-maximum likelihood |
| Figures | `qfinmodels.plots` | Efficient frontier, SML, payoffs, rolling volatility, duration–convexity error, VaR versus ES |

Long-only weights are optional. The unconstrained GMV solution is the closed-form mean–variance object; non-negative weights come from a bounded quadratic programme and are a restriction, not a mandate.

Identities with a known numerical check are tested. That is all the tests claim.

## Install and run

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/run_all.py
pytest
```

Dependencies: `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`, `pytest`. There is no market-data client.

`scripts/run_all.py` writes figures under `figures/` with a fixed seed. Those PNGs are output, not source data.

The notebook `notebooks/01_fixed_income_and_risk.ipynb` walks through bond valuation, duration–convexity, and loss quantiles on simulated returns.

## Tests

- Bond prices fall when yield rises for a fixed cash-flow schedule.
- Annuity present value matches the closed-form geometric sum.
- European put–call parity holds within tolerance.
- Binomial European call prices move toward Black–Scholes as the step count increases (loose tolerance).
- Portfolio weights sum to one; GMV weights satisfy the stated constraint set.
- Expected shortfall is at least as large as VaR on the same sample and level.
- Duration–convexity approximation error is smaller for a small yield shock than for a large shock.

## What this is not

Not a trading system, a signal library, or a performance record. Not a term-structure model, a default model, or a market-risk engine. Black–Scholes and binomial values are functions of the inputs you supply; they are not calibrated to quotes.

## Author

Dr. Pavanam Thomas  
GitHub: [pavanamthomas](https://github.com/pavanamthomas)  
Email: thomaspavanam@gmail.com

See `CITATION.cff`. MIT License; copyright 2026 Dr. Pavanam Thomas, `LICENSE`.
