"""Tests for equal-weight portfolio construction and aggregation."""

import numpy as np
import pandas as pd
import pytest

from portfolio_diversification.portfolio.construction import (
    equal_weights,
    issuer_exposure,
    portfolio_returns,
    portfolio_variance,
    portfolio_volatility,
    validate_weights,
)


def test_equal_weights_are_long_only_and_fully_invested() -> None:
    weights = equal_weights(["petr4", "vale3", "itub4"])

    assert list(weights.index) == ["PETR4", "VALE3", "ITUB4"]
    np.testing.assert_allclose(weights.to_numpy(), [1 / 3, 1 / 3, 1 / 3])
    assert weights.sum() == pytest.approx(1.0)


def test_weight_validation_rejects_negative_and_unfunded_weights() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        validate_weights(pd.Series([1.1, -0.1], index=["A", "B"]))
    with pytest.raises(ValueError, match="sum to one"):
        validate_weights(pd.Series([0.4, 0.4], index=["A", "B"]))


def test_portfolio_return_is_weighted_sum_of_simple_returns() -> None:
    returns = pd.DataFrame({"A": [0.10, -0.10], "B": [0.00, 0.20]})
    weights = pd.Series([0.25, 0.75], index=["A", "B"])

    result = portfolio_returns(returns, weights)

    np.testing.assert_allclose(result.to_numpy(), [0.025, 0.125])


def test_missing_returns_are_not_silently_zero_filled() -> None:
    returns = pd.DataFrame({"A": [0.10, np.nan], "B": [0.00, 0.20]})
    weights = equal_weights(["A", "B"])

    with pytest.raises(ValueError, match="missing observations"):
        portfolio_returns(returns, weights)
    assert portfolio_returns(returns, weights, missing="drop").tolist() == [0.05]


def test_variance_matches_matrix_relationship() -> None:
    covariance = pd.DataFrame(
        [[0.04, 0.01], [0.01, 0.09]],
        index=["A", "B"],
        columns=["A", "B"],
    )
    weights = pd.Series([0.25, 0.75], index=["A", "B"])
    expected = 0.25**2 * 0.04 + 2 * 0.25 * 0.75 * 0.01 + 0.75**2 * 0.09

    assert portfolio_variance(weights, covariance) == pytest.approx(expected)
    assert portfolio_volatility(weights, covariance) == pytest.approx(np.sqrt(expected))


def test_issuer_exposure_combines_share_classes() -> None:
    weights = pd.Series([0.2, 0.3, 0.5], index=["PETR3", "PETR4", "VALE3"])
    mapping = {"PETR3": "petrobras", "PETR4": "petrobras", "VALE3": "vale"}

    exposure = issuer_exposure(weights, mapping)

    assert exposure.to_dict() == {"petrobras": 0.5, "vale": 0.5}


@pytest.mark.parametrize("identifier", [None, np.nan, pd.NA, " "])
def test_missing_issuer_reports_affected_ticker(identifier) -> None:
    weights = equal_weights(["PETR4", "VALE3"])
    with pytest.raises(ValueError, match="VALE3"):
        issuer_exposure(weights, {"PETR4": "petrobras", "VALE3": identifier})


@pytest.mark.parametrize("invalid", [-1.2, np.inf, -np.inf])
def test_invalid_constituent_returns_are_rejected_before_aggregation(invalid: float) -> None:
    weights = equal_weights(["A", "B"])
    returns = pd.DataFrame({"A": [invalid], "B": [0.0]})
    with pytest.raises(ValueError, match="finite and at least -1"):
        portfolio_returns(returns, weights)
    returns.loc[0, "B"] = np.nan
    with pytest.raises(ValueError, match="finite and at least -1"):
        portfolio_returns(returns, weights, missing="drop")


def test_total_loss_is_a_valid_constituent_return() -> None:
    returns = pd.DataFrame({"A": [-1.0], "B": [0.0]})
    assert portfolio_returns(returns, equal_weights(["A", "B"])).iloc[0] == -0.5


def test_indefinite_covariance_rejected_even_when_weighted_variance_is_positive() -> None:
    weights = equal_weights(["A", "B"])
    covariance = pd.DataFrame(
        [[0.01, 0.02], [0.02, 0.01]], index=weights.index, columns=weights.index
    )
    with pytest.raises(ValueError, match="positive semidefinite"):
        portfolio_variance(weights, covariance)


def test_perfectly_correlated_assets_allow_singular_covariance() -> None:
    weights = equal_weights(["A", "B"])
    covariance = pd.DataFrame(0.01, index=weights.index, columns=weights.index)
    assert portfolio_volatility(weights, covariance) == pytest.approx(0.1)
