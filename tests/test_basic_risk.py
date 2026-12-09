"""Deterministic tests for fundamental portfolio risk metrics."""

import numpy as np
import pandas as pd
import pytest

from portfolio_diversification.risk.basic import (
    annualized_volatility,
    daily_variance,
    daily_volatility,
    downside_deviation,
    market_beta,
    maximum_drawdown,
)


def test_variance_and_volatility_match_manual_sample_formulas() -> None:
    returns = pd.Series([0.01, -0.01])

    assert daily_variance(returns) == pytest.approx(0.0002)
    assert daily_volatility(returns) == pytest.approx(np.sqrt(0.0002))
    assert annualized_volatility(returns) == pytest.approx(np.sqrt(0.0002 * 252))


def test_downside_deviation_uses_all_observations_in_denominator() -> None:
    returns = pd.Series([0.02, -0.01, -0.03, 0.01])
    expected = np.sqrt((0.0**2 + (-0.01) ** 2 + (-0.03) ** 2 + 0.0**2) / 4)

    assert downside_deviation(returns) == pytest.approx(expected)
    assert downside_deviation(returns, periods_per_year=252) == pytest.approx(
        expected * np.sqrt(252)
    )


def test_market_beta_matches_covariance_ratio() -> None:
    benchmark = pd.Series([0.01, 0.02, -0.01, 0.00])
    asset = 2.0 * benchmark + 0.005

    assert market_beta(asset, benchmark) == pytest.approx(2.0)


def test_maximum_drawdown_uses_compounded_wealth() -> None:
    returns = pd.Series([0.10, -0.20, 0.05, 0.10])

    assert maximum_drawdown(returns) == pytest.approx(0.20)
    assert maximum_drawdown(pd.Series([0.01, 0.02])) == pytest.approx(0.0)


def test_insufficient_samples_and_zero_variance_are_explicit() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        daily_variance(pd.Series([0.01]))
    with pytest.raises(ValueError, match="zero-variance benchmark"):
        market_beta(pd.Series([0.01, 0.02]), pd.Series([0.0, 0.0]))
    with pytest.raises(ValueError, match="less than -1"):
        maximum_drawdown(pd.Series([-1.01]))


@pytest.mark.parametrize(
    ("returns", "expected"),
    [
        ([-0.20, 0.10], 0.20),
        ([-1.0], 1.0),
        ([0.25, -1.0, 0.50], 1.0),
        ([np.nan, -0.20, 0.10, np.nan], 0.20),
    ],
)
def test_drawdown_includes_initial_wealth(returns, expected) -> None:
    assert maximum_drawdown(pd.Series(returns)) == pytest.approx(expected)


def test_drawdown_is_unavailable_across_internal_gap() -> None:
    returns = pd.Series([0.10, -0.10, pd.NA, -0.10], dtype="Float64")
    assert np.isnan(maximum_drawdown(returns))


@pytest.mark.parametrize("scale", [1e-9, 1e-180])
def test_market_beta_with_small_nonconstant_benchmark(scale: float) -> None:
    benchmark = pd.Series([-scale, 0.0, scale])
    assert market_beta(2 * benchmark, benchmark) == pytest.approx(2.0)


def test_market_beta_uses_only_observed_pairs() -> None:
    asset = pd.Series([0.04, np.nan, 0.02, -0.80], index=[1, 2, 3, 4])
    benchmark = pd.Series([-0.01, 0.02, 0.03, 0.01], index=[0, 1, 2, 3])
    assert market_beta(asset, benchmark) == pytest.approx(2.0)


@pytest.mark.parametrize("invalid", [-1.2, np.inf, -np.inf, 0.1j])
def test_all_metrics_reject_invalid_simple_returns(invalid) -> None:
    returns = pd.Series([0.01, invalid])
    for metric in (daily_variance, daily_volatility, annualized_volatility,
                   downside_deviation, maximum_drawdown):
        with pytest.raises(ValueError, match="less than -1|finite|real numbers"):
            metric(returns)
    benchmark = pd.Series([0.01, -0.01])
    for asset, market in [(returns, benchmark), (benchmark, returns)]:
        with pytest.raises(ValueError, match="less than -1|finite|real numbers"):
            market_beta(asset, market)
