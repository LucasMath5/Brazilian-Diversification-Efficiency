"""Classical equal-weight homogeneous-correlation diversification model.

The model assumes identical individual variances and a single common pairwise correlation. These
are theoretical restrictions, not claims about empirical Brazilian equities. For ``N`` assets the
equicorrelation matrix is valid only when ``-1 / (N - 1) <= rho <= 1``. An infinite-universe risk
floor is meaningful only for nonnegative correlation.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def theoretical_portfolio_variance(
    portfolio_size: int,
    *,
    individual_variance: float,
    correlation: float,
) -> float:
    """Return ``variance * (correlation + (1 - correlation) / N)``."""

    _validate_inputs(portfolio_size, individual_variance, correlation)
    if portfolio_size == 1:
        return float(individual_variance)
    if correlation < 0:
        # Factor the variance around the admissible boundary, where it vanishes.
        gap = correlation - _minimum_correlation(portfolio_size)
        return float(individual_variance * (gap * ((portfolio_size - 1) / portfolio_size)))
    return float(
        individual_variance
        * (correlation + (1.0 - correlation) / portfolio_size)
    )


def theoretical_portfolio_volatility(
    portfolio_size: int,
    *,
    individual_variance: float,
    correlation: float,
) -> float:
    """Return the square root of theoretical portfolio variance."""

    return float(
        np.sqrt(
            theoretical_portfolio_variance(
                portfolio_size,
                individual_variance=individual_variance,
                correlation=correlation,
            )
        )
    )


def asymptotic_variance_floor(
    *,
    individual_variance: float,
    correlation: float,
) -> float:
    """Return the infinite-portfolio variance floor ``variance * correlation``."""

    _validate_common_inputs(individual_variance, correlation)
    if correlation < 0:
        raise ValueError("an asymptotic equicorrelation model requires nonnegative correlation")
    return float(individual_variance * correlation)


def diversifiable_variance(
    *,
    individual_variance: float,
    correlation: float,
) -> float:
    """Return single-asset variance above the nonnegative asymptotic risk floor."""

    floor = asymptotic_variance_floor(
        individual_variance=individual_variance,
        correlation=correlation,
    )
    return float(individual_variance - floor)


def marginal_variance_reduction(
    portfolio_size: int,
    *,
    individual_variance: float,
    correlation: float,
) -> float:
    """Return variance reduction from increasing portfolio size from ``N`` to ``N + 1``."""

    current = theoretical_portfolio_variance(
        portfolio_size,
        individual_variance=individual_variance,
        correlation=correlation,
    )
    following = theoretical_portfolio_variance(
        portfolio_size + 1,
        individual_variance=individual_variance,
        correlation=correlation,
    )
    return float(current - following)


def diversification_efficiency(
    portfolio_size: int,
    *,
    individual_variance: float,
    correlation: float,
) -> float:
    """Return the fraction of asymptotically diversifiable variance removed at size ``N``."""

    _validate_inputs(portfolio_size, individual_variance, correlation)
    if correlation < 0:
        raise ValueError("an asymptotic equicorrelation model requires nonnegative correlation")
    if individual_variance == 0.0 or correlation == 1.0:
        raise ValueError(
            "diversification efficiency is undefined when diversifiable variance is zero"
        )
    return 1.0 - 1.0 / portfolio_size


def theoretical_curve(
    portfolio_sizes: Iterable[int],
    *,
    individual_variance: float,
    correlation: float,
) -> pd.DataFrame:
    """Return risk at each requested size and NaN for an infeasible next-size benefit."""

    sizes = tuple(portfolio_sizes)
    if not sizes:
        raise ValueError("portfolio_sizes cannot be empty")
    rows = []
    for size in sizes:
        variance = theoretical_portfolio_variance(
            size, individual_variance=individual_variance, correlation=correlation
        )
        marginal = np.nan
        if correlation >= _minimum_correlation(size + 1):
            marginal = marginal_variance_reduction(
                size, individual_variance=individual_variance, correlation=correlation
            )
        rows.append(
            {
                "portfolio_size": size,
                "variance": variance,
                "volatility": np.sqrt(variance),
                "marginal_variance_reduction": marginal,
            }
        )
    return pd.DataFrame(rows).set_index("portfolio_size")


def _minimum_correlation(portfolio_size: int) -> float:
    return -1.0 if portfolio_size == 1 else -1.0 / (portfolio_size - 1)


def _validate_inputs(
    portfolio_size: int,
    individual_variance: float,
    correlation: float,
) -> None:
    _validate_common_inputs(individual_variance, correlation)
    if not isinstance(portfolio_size, int) or isinstance(portfolio_size, bool):
        raise ValueError("portfolio_size must be an integer")
    if portfolio_size <= 0:
        raise ValueError("portfolio_size must be positive")
    lower_bound = _minimum_correlation(portfolio_size)
    if correlation < lower_bound:
        raise ValueError(
            f"correlation {correlation} is below the admissible bound {lower_bound} "
            f"for portfolio_size={portfolio_size}"
        )


def _validate_common_inputs(individual_variance: float, correlation: float) -> None:
    if not np.isfinite(individual_variance) or individual_variance < 0:
        raise ValueError("individual_variance must be finite and nonnegative")
    if not np.isfinite(correlation) or not -1.0 <= correlation <= 1.0:
        raise ValueError("correlation must be finite and between -1 and 1")
