"""Financial return calculations with explicit compounding conventions.

Simple returns must be used for cross-sectional portfolio aggregation because a portfolio return is
the weighted sum of constituent simple returns. Log returns are additive through time but not across
assets. Annualization assumes that the observed sample is representative and that the configured
number of periods per year (252 for daily B3 research by default) is appropriate.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


ReturnData = pd.Series | pd.DataFrame


def simple_returns(prices: ReturnData, *, drop_first: bool = True) -> ReturnData:
    """Calculate fractional returns, leaving missing quotes and zero bases undefined."""

    _validate_prices(prices)
    previous = prices.shift(1)
    result = prices.div(previous.where(previous.ne(0))) - 1.0
    return result.iloc[1:] if drop_first else result


def log_returns(prices: ReturnData, *, drop_first: bool = True) -> ReturnData:
    """Calculate continuously compounded returns from strictly positive prices."""

    _validate_prices(prices)
    if bool(prices.le(0).to_numpy().any()):
        raise ValueError("log returns require strictly positive prices")
    result = np.log(prices / prices.shift(1))
    return result.iloc[1:] if drop_first else result


def cumulative_returns(
    returns: ReturnData,
    *,
    return_type: Literal["simple", "log"] = "simple",
) -> ReturnData:
    """Compound from the start of each series. A missing return breaks its chain."""

    _validate_returns(returns)
    if return_type == "simple":
        if bool(returns.lt(-1).to_numpy().any()):
            raise ValueError("simple returns cannot be less than -1")
        return (1.0 + returns).cumprod(skipna=False) - 1.0
    if return_type == "log":
        return np.expm1(returns.cumsum(skipna=False))
    raise ValueError("return_type must be 'simple' or 'log'")


def annualized_returns(
    returns: ReturnData,
    *,
    periods_per_year: int = 252,
    return_type: Literal["simple", "log"] = "simple",
) -> pd.Series | float:
    """Annualize each series using geometric compounding and its nonmissing count.

    For simple returns the calculation is ``prod(1 + r) ** (periods/n) - 1``. For log
    returns it is ``exp(mean(log_return) * periods) - 1``. Columns with no observations
    return ``NaN``; a total loss represented by a simple return of -1 annualizes to -1.
    """

    _validate_returns(returns)
    if not isinstance(periods_per_year, int) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be a positive integer")
    if return_type == "simple":
        if bool(returns.lt(-1).to_numpy().any()):
            raise ValueError("simple returns cannot be less than -1")
        return _annualize_simple(returns, periods_per_year)
    if return_type == "log":
        means = returns.mean(skipna=True)
        counts = returns.count()
        result = np.expm1(means * periods_per_year)
        return result.where(counts > 0, np.nan) if isinstance(result, pd.Series) else result
    raise ValueError("return_type must be 'simple' or 'log'")


def benchmark_relative_returns(
    asset_returns: ReturnData,
    benchmark_returns: pd.Series,
    *,
    method: Literal["difference", "ratio"] = "difference",
) -> ReturnData:
    """Calculate benchmark-relative simple returns on aligned dates.

    ``difference`` returns arithmetic active return ``r_asset - r_benchmark``. ``ratio`` returns
    the exact one-period relative wealth change ``(1 + r_asset) / (1 + r_benchmark) - 1``.
    """

    _validate_returns(asset_returns)
    _validate_returns(benchmark_returns)
    if benchmark_returns.lt(-1).any():
        raise ValueError("benchmark returns cannot be less than -1")
    if isinstance(asset_returns, pd.DataFrame):
        aligned_assets, aligned_benchmark = asset_returns.align(
            benchmark_returns,
            join="inner",
            axis=0,
        )
    else:
        aligned_assets, aligned_benchmark = asset_returns.align(
            benchmark_returns,
            join="inner",
        )
    if method == "difference":
        return aligned_assets.sub(aligned_benchmark, axis=0)
    if method == "ratio":
        if aligned_benchmark.eq(-1).any():
            raise ValueError("benchmark returns must be greater than -1 for relative wealth")
        return aligned_assets.add(1.0).div(aligned_benchmark.add(1.0), axis=0) - 1.0
    raise ValueError("method must be 'difference' or 'ratio'")


def _annualize_simple(returns: ReturnData, periods_per_year: int) -> pd.Series | float:
    if isinstance(returns, pd.DataFrame):
        counts = returns.count()
        growth = (1.0 + returns).prod(skipna=True)
        annualized = growth.pow(periods_per_year / counts) - 1.0
        annualized[counts == 0] = np.nan
        return annualized
    count = int(returns.count())
    if count == 0:
        return float("nan")
    growth = float((1.0 + returns).prod(skipna=True))
    return growth ** (periods_per_year / count) - 1.0


def _validate_prices(prices: ReturnData) -> None:
    if not isinstance(prices, (pd.Series, pd.DataFrame)) or prices.empty:
        raise ValueError("prices must be a nonempty pandas Series or DataFrame")
    if int(prices.notna().to_numpy().sum()) == 0:
        raise ValueError("prices must contain at least one observation")


def _validate_returns(returns: ReturnData) -> None:
    if not isinstance(returns, (pd.Series, pd.DataFrame)) or returns.empty:
        raise ValueError("returns must be a nonempty pandas Series or DataFrame")
