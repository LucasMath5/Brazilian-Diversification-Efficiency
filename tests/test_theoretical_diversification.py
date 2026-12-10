"""Tests for the homogeneous-correlation diversification model."""

import numpy as np
import pytest

from portfolio_diversification.diversification.theoretical import (
    asymptotic_variance_floor,
    diversification_efficiency,
    diversifiable_variance,
    marginal_variance_reduction,
    theoretical_curve,
    theoretical_portfolio_variance,
    theoretical_portfolio_volatility,
)


def test_variance_and_volatility_follow_closed_form() -> None:
    variance = theoretical_portfolio_variance(
        4,
        individual_variance=0.04,
        correlation=0.25,
    )

    assert variance == pytest.approx(0.04 * (0.25 + 0.75 / 4))
    assert theoretical_portfolio_volatility(
        4,
        individual_variance=0.04,
        correlation=0.25,
    ) == pytest.approx(np.sqrt(variance))


def test_floor_diversifiable_variance_and_efficiency() -> None:
    assert asymptotic_variance_floor(
        individual_variance=0.04,
        correlation=0.25,
    ) == pytest.approx(0.01)
    assert diversifiable_variance(
        individual_variance=0.04,
        correlation=0.25,
    ) == pytest.approx(0.03)
    assert diversification_efficiency(
        4,
        individual_variance=0.04,
        correlation=0.25,
    ) == pytest.approx(0.75)


def test_marginal_reduction_diminishes_with_size() -> None:
    first = marginal_variance_reduction(
        1,
        individual_variance=0.04,
        correlation=0.25,
    )
    later = marginal_variance_reduction(
        10,
        individual_variance=0.04,
        correlation=0.25,
    )

    assert first == pytest.approx(0.015)
    assert later < first


def test_admissible_negative_correlation_depends_on_portfolio_size() -> None:
    assert theoretical_portfolio_variance(
        3,
        individual_variance=0.04,
        correlation=-0.5,
    ) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="below the admissible bound"):
        theoretical_portfolio_variance(
            4,
            individual_variance=0.04,
            correlation=-0.5,
        )
    with pytest.raises(ValueError, match="requires nonnegative"):
        asymptotic_variance_floor(individual_variance=0.04, correlation=-0.1)


def test_curve_labels_requested_sizes_without_empirical_claims() -> None:
    curve = theoretical_curve(
        [1, 2, 5],
        individual_variance=0.04,
        correlation=0.25,
    )

    assert list(curve.index) == [1, 2, 5]
    assert list(curve.columns) == [
        "variance",
        "volatility",
        "marginal_variance_reduction",
    ]


def test_curve_preserves_last_feasible_size() -> None:
    curve = theoretical_curve([1, 2, 3], individual_variance=0.04, correlation=-0.5)
    np.testing.assert_allclose(curve["variance"], [0.04, 0.01, 0.0])
    np.testing.assert_allclose(curve["volatility"], [0.2, 0.1, 0.0])
    np.testing.assert_allclose(curve["marginal_variance_reduction"], [0.03, 0.01, np.nan])
    with pytest.raises(ValueError, match="below the admissible bound"):
        theoretical_curve([3, 4], individual_variance=0.04, correlation=-0.5)


def test_variance_and_volatility_at_negative_correlation_boundary() -> None:
    for metric in (theoretical_portfolio_variance, theoretical_portfolio_volatility):
        assert metric(6, individual_variance=0.04, correlation=-0.2) == 0.0
        assert metric(6, individual_variance=0.04, correlation=np.nextafter(-0.2, 0.0)) > 0


@pytest.mark.parametrize("variance", [0.04, 1e-10, 1e-300])
def test_efficiency_is_independent_of_variance_scale(variance: float) -> None:
    assert diversification_efficiency(4, individual_variance=variance, correlation=0.25) == 0.75


@pytest.mark.parametrize("variance, rho", [(0.0, 0.25), (0.04, 1.0)])
def test_efficiency_requires_diversifiable_variance(variance: float, rho: float) -> None:
    with pytest.raises(ValueError, match="diversifiable variance is zero"):
        diversification_efficiency(4, individual_variance=variance, correlation=rho)
