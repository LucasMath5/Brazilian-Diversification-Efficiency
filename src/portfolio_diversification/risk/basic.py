"""Fundamental risk metrics for simple periodic return series.

Variance and volatility use the sample estimator (``ddof=1``). Annual volatility scales periodic
volatility by the square root of the configured periods per year. Downside deviation is the square
root of the mean squared shortfall relative to a periodic target, with all valid observations in the
denominator. Maximum drawdown is reported as a nonnegative loss fraction between zero and one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_variance(returns: pd.Series) -> float:
    """Return sample variance of valid daily simple returns."""

    clean = _clean_series(returns, minimum=2)
    return float(clean.var(ddof=1))


def daily_volatility(returns: pd.Series) -> float:
    """Return sample standard deviation of valid daily simple returns."""

    return float(np.sqrt(daily_variance(returns)))


def annualized_volatility(returns: pd.Series, *, periods_per_year: int = 252) -> float:
    """Annualize periodic sample volatility with square-root-of-time scaling."""

    if not isinstance(periods_per_year, int) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be a positive integer")
    return daily_volatility(returns) * float(np.sqrt(periods_per_year))


def downside_deviation(
    returns: pd.Series,
    *,
    target: float = 0.0,
    periods_per_year: int | None = None,
) -> float:
    """Return target semideviation, optionally annualized by square-root-of-time."""

    clean = _clean_series(returns, minimum=1)
    if not np.isfinite(target):
        raise ValueError("target must be finite")
    shortfall = np.minimum(clean.to_numpy(dtype=float) - target, 0.0)
    deviation = float(np.sqrt(np.mean(np.square(shortfall))))
    if periods_per_year is None:
        return deviation
    if not isinstance(periods_per_year, int) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be a positive integer")
    return deviation * float(np.sqrt(periods_per_year))


def market_beta(asset_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Estimate beta as sample covariance with the benchmark divided by its variance."""

    asset = _clean_series(asset_returns, minimum=2)
    benchmark = _clean_series(benchmark_returns, minimum=2)
    aligned = pd.concat(
        [asset.rename("asset"), benchmark.rename("benchmark")],
        axis=1,
        join="inner",
    )
    if len(aligned) < 2:
        raise ValueError("market beta requires at least two aligned observations")
    offsets = aligned["benchmark"] - aligned["benchmark"].min()
    spread = float(offsets.max())
    if spread == 0.0:
        raise ValueError("market beta is undefined for a zero-variance benchmark")
    # Scaling before squaring keeps small benchmark movements numerically distinguishable.
    scaled = offsets / spread
    covariance = aligned["asset"].cov(scaled, ddof=1)
    return float(covariance / scaled.var(ddof=1) / spread)


def maximum_drawdown(returns: pd.Series) -> float:
    """Measure the largest loss from initial capital or a later peak.

    Leading and trailing missing values delimit the observed period. A missing value
    inside that period makes the full-period drawdown unavailable (NaN).
    """

    clean = _clean_series(returns, minimum=1)
    observed = np.flatnonzero(returns.notna())
    if observed[-1] - observed[0] + 1 != len(clean):
        return float("nan")
    wealth_relative_to_peak = 1.0
    largest_loss = 0.0
    for period_return in clean:
        wealth_relative_to_peak = min(1.0, wealth_relative_to_peak * (1.0 + period_return))
        largest_loss = max(largest_loss, 1.0 - wealth_relative_to_peak)
    return largest_loss


def _clean_series(returns: pd.Series, *, minimum: int) -> pd.Series:
    if not isinstance(returns, pd.Series) or returns.empty:
        raise ValueError("returns must be a nonempty pandas Series")
    numeric = pd.to_numeric(returns.dropna())
    if pd.api.types.is_complex_dtype(numeric.dtype):
        raise ValueError("simple returns must be real numbers")
    clean = numeric.astype(float)
    if len(clean) < minimum:
        raise ValueError(f"risk metric requires at least {minimum} valid observations")
    if not np.isfinite(clean.to_numpy()).all():
        raise ValueError("returns must contain only finite values after dropping missing data")
    if clean.lt(-1.0).any():
        raise ValueError("simple returns cannot be less than -1")
    return clean
