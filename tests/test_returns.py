"""Manually calculated tests for financial return transformations."""

import math

import numpy as np
import pandas as pd
import pytest

from portfolio_diversification.data.returns import (
    annualized_returns,
    benchmark_relative_returns,
    cumulative_returns,
    log_returns,
    simple_returns,
)


def test_simple_and_log_returns_match_manual_calculation() -> None:
    prices = pd.Series([100.0, 110.0, 99.0], index=pd.date_range("2024-01-01", periods=3))

    simple = simple_returns(prices)
    logarithmic = log_returns(prices)

    np.testing.assert_allclose(simple.to_numpy(), [0.10, -0.10])
    np.testing.assert_allclose(
        logarithmic.to_numpy(),
        [math.log(1.10), math.log(0.90)],
    )


def test_missing_price_is_not_interpreted_as_zero_return() -> None:
    prices = pd.Series([100.0, np.nan, 101.0])

    result = simple_returns(prices, drop_first=False)

    assert result.isna().all()


def test_cumulative_and_annualized_simple_returns() -> None:
    returns = pd.Series([0.10, -0.10])

    cumulative = cumulative_returns(returns)
    annualized = annualized_returns(returns, periods_per_year=2)

    np.testing.assert_allclose(cumulative.to_numpy(), [0.10, -0.01])
    assert annualized == pytest.approx(-0.01)


def test_log_compounding_matches_simple_compounding() -> None:
    simple = pd.Series([0.10, -0.10])
    logs = np.log1p(simple)

    assert cumulative_returns(logs, return_type="log").iloc[-1] == pytest.approx(-0.01)
    assert annualized_returns(
        logs,
        periods_per_year=2,
        return_type="log",
    ) == pytest.approx(-0.01)


def test_benchmark_relative_return_methods() -> None:
    index = pd.date_range("2024-01-01", periods=2)
    assets = pd.DataFrame({"A": [0.10, 0.00], "B": [0.05, -0.05]}, index=index)
    benchmark = pd.Series([0.05, -0.02], index=index)

    difference = benchmark_relative_returns(assets, benchmark)
    ratio = benchmark_relative_returns(assets, benchmark, method="ratio")

    assert difference.loc[index[0], "A"] == pytest.approx(0.05)
    assert ratio.loc[index[0], "A"] == pytest.approx(1.10 / 1.05 - 1.0)
    assert ratio.loc[index[1], "B"] == pytest.approx(0.95 / 0.98 - 1.0)


def test_invalid_return_domains_raise() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        log_returns(pd.Series([1.0, 0.0]))
    with pytest.raises(ValueError, match="less than -1"):
        cumulative_returns(pd.Series([-1.01]))
    with pytest.raises(ValueError, match="less than -1"):
        benchmark_relative_returns(pd.Series([0.0]), pd.Series([-1.01]))


def test_simple_returns_after_zero_price() -> None:
    prices = pd.Series([100.0, 0.0, 101.0, 202.0])
    np.testing.assert_allclose(simple_returns(prices), [-1.0, np.nan, 1.0])


@pytest.mark.parametrize("return_type", ["simple", "log"])
def test_missing_price_breaks_only_affected_cumulative_series(return_type: str) -> None:
    prices = pd.DataFrame({
        "A": [100.0, 110.0, np.nan, 120.0, 132.0],
        "B": [100.0, 110.0, 110.0, 120.0, 132.0],
    })
    returns = simple_returns(prices) if return_type == "simple" else log_returns(prices)
    cumulative = cumulative_returns(returns, return_type=return_type)
    np.testing.assert_allclose(cumulative["A"], [0.10, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(cumulative["B"], [0.10, 0.10, 0.20, 0.32])


def test_total_benchmark_loss_allows_difference_but_ratio_is_undefined() -> None:
    asset = pd.Series([0.0])
    benchmark = pd.Series([-1.0])
    assert benchmark_relative_returns(asset, benchmark).iloc[0] == 1.0
    with pytest.raises(ValueError, match="greater than -1"):
        benchmark_relative_returns(asset, benchmark, method="ratio")
