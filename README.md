# Brazilian Portfolio Diversification — Optimal Number of Assets

This repository develops a reproducible quantitative research framework for studying how
portfolio risk changes as Brazilian equities are added to a portfolio. Its purpose is empirical
research, not stock selection or personalized investment advice.

## Research question

How many stocks are necessary to achieve effective portfolio diversification in the Brazilian
equity market, and when does the marginal risk reduction from another stock become negligible?

There is deliberately no predetermined answer. An effective size depends on the eligible equity
universe, period, risk measure, estimator, selection rule, diversification threshold, and required
confidence level. Statistical effectiveness is distinct from an economically optimal portfolio.

## Objectives

- Estimate risk distributions for randomly selected, equal-weight Brazilian equity portfolios.
- Measure diminishing marginal risk reduction and the uncertainty caused by security selection.
- Compare analytical diversification benchmarks with Monte Carlo evidence.
- Test sensitivity to sectors, market regimes, tail-risk measures, covariance estimators, and
  portfolio weighting rules.
- Evaluate historical-sampling uncertainty, out-of-sample behavior, and transaction costs.
- Produce an auditable computational paper whose conclusions can be reproduced from configuration.

## Hypotheses

The experiments will test, rather than assume, the following claims:

1. Marginal diversification benefits diminish as portfolio size increases.
2. A subset of the eligible universe captures a substantial share of achievable risk reduction.
3. Sector-aware selection can reach comparable diversification with fewer holdings.
4. Effective portfolio size varies with volatility and correlation regimes.
5. Volatility, downside risk, tail risk, and drawdown imply different effective sizes.
6. Larger portfolios reduce the dispersion of outcomes caused by random security selection.
7. Common market and sector factors impose a non-diversifiable risk floor.

## Proposed methodology

The baseline experiment forms long-only, fully invested, equal-weight portfolios sampled without
replacement. For each portfolio size, Monte Carlo distributions are compared with an exact
finite-universe expected-variance benchmark. Risk curves are summarized with marginal reduction,
diversification-efficiency, elbow, constrained curve-fit, proximity, and probabilistic criteria.

Aligned multivariate returns are resampled with time-series-aware bootstrap methods. Extensions
compare sector-aware samples, historical and statistical regimes, rolling windows, alternative risk
metrics and covariance estimators, issuer-level uniqueness, weighting rules, and walk-forward
evaluation. All randomness uses recorded deterministic seeds. Empirical claims will only be added
after the corresponding experiment has run successfully.

## Brazilian market scope

The intended universes include Ibovespa, IBrX 100, Small Cap, broader liquid B3 listings, and custom
lists. Every result must identify whether membership is current, fixed, or point-in-time. Different
share classes from the same issuer can be collapsed to prevent overstating issuer diversification.
Prices are denominated in Brazilian reais by default.

## Expected limitations

- Free providers may have incomplete histories, corporate-action metadata, or delisted securities.
- A current-constituent universe creates survivorship and look-ahead concerns for historical work.
- Thin trading, suspensions, and changing liquidity can affect covariance and tail-risk estimates.
- Tail and stressed-regime samples can be too small for precise inference.
- Modelled transaction costs and risk floors are estimates, not directly observed facts.
- Results for a historical sample do not guarantee future performance.

These limitations will be measured where possible and disclosed rather than silently corrected with
synthetic observations.

## Reproducibility principles

- Python 3.11 or newer and a versioned dependency specification.
- Central experiment configuration and deterministic random seeds.
- Provider-independent ingestion with local CSV/Parquet support and cache manifests.
- Research notebooks that call tested package code instead of duplicating core logic.
- Structured results, figures, data-quality reports, and experiment metadata.
- A network-independent synthetic mode for tests and continuous integration.

See [REFERENCES.md](REFERENCES.md) for the academic foundations of the study.

## Current status

The repository structure and research design are initialized. No market data have been acquired and
no empirical findings are claimed yet.

