"""Tests for covariance, correlation, rolling estimates, and diagnostics."""

import numpy as np
import pandas as pd
import pytest

from portfolio_diversification.statistics.covariance import (
    correlation_matrix,
    diagnose_matrix,
    rolling_correlation,
    rolling_covariance,
    sample_covariance,
)


def deterministic_returns() -> pd.DataFrame:
    return pd.DataFrame(
        {"A": [0.01, 0.02, 0.03], "B": [0.03, 0.02, 0.01]},
        index=pd.date_range("2024-01-01", periods=3),
    )


def test_sample_covariance_matches_manual_values() -> None:
    matrix = sample_covariance(deterministic_returns())

    expected = np.array([[0.0001, -0.0001], [-0.0001, 0.0001]])
    np.testing.assert_allclose(matrix.to_numpy(), expected)


def test_pearson_and_spearman_correlation() -> None:
    returns = deterministic_returns()

    pearson = correlation_matrix(returns, method="pearson")
    spearman = correlation_matrix(returns, method="spearman")

    assert pearson.loc["A", "B"] == pytest.approx(-1.0)
    assert spearman.loc["A", "B"] == pytest.approx(-1.0)


def test_listwise_and_pairwise_missing_policies_differ() -> None:
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, 0.03, 0.04, np.nan, np.nan],
            "B": [0.04, 0.03, np.nan, np.nan, 0.02, 0.01],
            "C": [np.nan, np.nan, 0.03, 0.02, 0.01, 0.00],
        }
    )

    listwise = sample_covariance(returns, missing="listwise")
    pairwise = sample_covariance(returns, missing="pairwise")

    assert listwise.isna().all(axis=None)
    assert pairwise.notna().all(axis=None)
    assert not listwise.equals(pairwise)


def test_diagnostics_identify_valid_and_invalid_matrices() -> None:
    covariance = sample_covariance(deterministic_returns())
    diagnostics = diagnose_matrix(covariance)

    assert diagnostics.is_symmetric is True
    assert diagnostics.positive_semidefinite is True
    assert diagnostics.minimum_eigenvalue is not None
    assert diagnostics.rank == 1

    asymmetric = pd.DataFrame([[1.0, 2.0], [0.0, 1.0]], columns=["A", "B"])
    invalid = diagnose_matrix(asymmetric)
    assert invalid.is_symmetric is False
    assert invalid.positive_semidefinite is None


def test_correlation_diagnostics_check_unit_diagonal() -> None:
    correlation = pd.DataFrame([[1.0, 0.2], [0.2, 0.9]], columns=["A", "B"])
    diagnostics = diagnose_matrix(correlation, expect_correlation=True)

    assert diagnostics.unit_diagonal is False


def test_rolling_covariance_uses_trailing_windows() -> None:
    returns = pd.DataFrame(
        {"A": [0.01, 0.02, 0.03, 0.04], "B": [0.02, 0.04, 0.06, 0.08]},
        index=pd.date_range("2024-01-01", periods=4),
    )

    rolling = rolling_covariance(returns, window=3)

    assert list(rolling) == list(returns.index[2:])
    expected_first = sample_covariance(returns.iloc[:3], minimum_periods=3)
    pd.testing.assert_frame_equal(rolling[returns.index[2]], expected_first)


@pytest.mark.parametrize("estimate", [rolling_covariance, rolling_correlation])
@pytest.mark.parametrize("positions", [[0, 2, 1], [0, 1, 1]])
def test_rolling_requires_unique_chronological_dates(estimate, positions) -> None:
    returns = deterministic_returns().iloc[positions]
    with pytest.raises(ValueError, match="unique, increasing"):
        estimate(returns, window=2)


@pytest.mark.parametrize("estimate", [rolling_covariance, rolling_correlation])
def test_short_series_still_validates_rolling_options(estimate) -> None:
    returns = deterministic_returns()
    assert estimate(returns, window=4) == {}
    for invalid_minimum in (0, 1, 5):
        with pytest.raises(ValueError, match="minimum_periods"):
            estimate(returns, window=4, minimum_periods=invalid_minimum)
    with pytest.raises(ValueError, match="missing"):
        estimate(returns, window=4, missing="invalid")


def test_short_series_still_validates_estimator_specific_options() -> None:
    returns = deterministic_returns()
    with pytest.raises(ValueError, match="method"):
        rolling_correlation(returns, window=4, method="invalid")
    with pytest.raises(ValueError, match="annualization_factor"):
        rolling_covariance(returns, window=4, annualization_factor=np.nan)


@pytest.mark.parametrize("estimate", [rolling_covariance, rolling_correlation])
def test_rolling_minimum_periods_controls_missing_data_threshold(estimate) -> None:
    returns = deterministic_returns()
    returns.iloc[1, 0] = np.nan
    end = returns.index[-1]
    assert estimate(returns, window=3)[end].isna().all(axis=None)
    assert estimate(returns, window=3, minimum_periods=2)[end].notna().all(axis=None)
