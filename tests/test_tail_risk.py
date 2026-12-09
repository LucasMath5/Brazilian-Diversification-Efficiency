"""Tests for historical and Gaussian loss-tail estimators."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from portfolio_diversification.risk.tail import (
    gaussian_expected_shortfall,
    gaussian_var,
    historical_expected_shortfall,
    historical_var,
)


def test_historical_var_uses_positive_loss_quantile_and_selected_interpolation() -> None:
    returns = pd.Series([-0.10, -0.05, 0.00, 0.02])

    estimate = historical_var(returns, confidence=0.75)

    assert estimate.value == pytest.approx(0.0625)
    assert estimate.parameters["quantile_method"] == "linear"
    assert estimate.parameters["loss_convention"] == "positive"


def test_historical_expected_shortfall_uses_fractional_boundary_weight() -> None:
    returns = pd.Series([-0.10, -0.05, 0.00, 0.02])

    estimate = historical_expected_shortfall(returns, confidence=0.625)

    # Tail mass is 1.5 observations: full 10% loss plus half of the 5% loss.
    assert estimate.value == pytest.approx((0.10 + 0.5 * 0.05) / 1.5)
    assert estimate.parameters["finite_sample_tail_mass"] == pytest.approx(1.5)
    assert estimate.parameters["boundary_weight"] == pytest.approx(0.5)


def test_gaussian_estimators_match_closed_form() -> None:
    returns = pd.Series([-0.01, 0.01])
    confidence = 0.95
    sigma = float(returns.std(ddof=1))
    z_score = float(norm.ppf(confidence))

    var = gaussian_var(returns, confidence=confidence)
    expected_shortfall = gaussian_expected_shortfall(returns, confidence=confidence)

    assert var.value == pytest.approx(z_score * sigma)
    assert expected_shortfall.value == pytest.approx(
        sigma * norm.pdf(z_score) / (1.0 - confidence)
    )


def test_small_tail_samples_return_explicit_warning() -> None:
    returns = pd.Series(np.linspace(-0.02, 0.02, 100))

    estimate = historical_var(
        returns,
        confidence=0.99,
        minimum_tail_observations=20,
    )

    assert len(estimate.warnings) == 1
    assert "only 1.000 expected tail observations" in estimate.warnings[0]


def test_invalid_confidence_and_insufficient_gaussian_sample_raise() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        historical_var(pd.Series([0.0]), confidence=1.0)
    with pytest.raises(ValueError, match="at least 2"):
        gaussian_var(pd.Series([0.0]))


@pytest.mark.parametrize("estimate", [
    historical_var, historical_expected_shortfall, gaussian_var, gaussian_expected_shortfall,
])
def test_tail_estimators_validate_observed_simple_returns(estimate) -> None:
    for invalid in [-1.2, np.inf, -np.inf, 0.1j]:
        with pytest.raises(ValueError, match="less than -1|finite|real numbers"):
            estimate(pd.Series([0.0, invalid]))
    result = estimate(pd.Series([-1.0, np.nan, -1.0]))
    assert result.value == pytest.approx(1.0)
    assert result.observations == 2


def test_historical_shortfall_retains_tiny_fractional_tail() -> None:
    confidence = np.nextafter(1.0, 0.0)
    result = historical_expected_shortfall(pd.Series([-0.1]), confidence=confidence)
    assert result.value == pytest.approx(0.1)


@pytest.mark.parametrize("count, warn", [(199, True), (200, False), (201, False)])
def test_tail_sample_warning_at_decimal_confidence_boundary(count, warn) -> None:
    result = historical_expected_shortfall(pd.Series(np.zeros(count)), confidence=0.90)
    assert bool(result.warnings) == warn
    if count == 200:
        assert result.parameters["boundary_weight"] == 0
