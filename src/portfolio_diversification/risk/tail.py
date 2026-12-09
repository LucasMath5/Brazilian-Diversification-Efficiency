"""Historical and Gaussian tail-risk estimators.

All estimators use the positive-loss convention ``loss = -return``: a larger positive result means
a worse loss. Historical VaR uses NumPy's explicitly selected quantile method (linear by default).
Historical Expected Shortfall is the exact equal-mass empirical tail mean, including a fractional
weight on the boundary observation when ``n * (1 - confidence)`` is not an integer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from portfolio_diversification.risk.basic import _clean_series

QuantileMethod = Literal["linear", "lower", "higher", "midpoint", "nearest"]


@dataclass(frozen=True, slots=True)
class TailRiskEstimate:
    """A tail-risk value together with its conventions and reliability warnings."""

    value: float
    confidence: float
    observations: int
    method: str
    warnings: tuple[str, ...] = ()
    parameters: dict[str, float | str] = field(default_factory=dict)


def historical_var(
    returns: pd.Series,
    *,
    confidence: float = 0.95,
    quantile_method: QuantileMethod = "linear",
    minimum_tail_observations: int = 20,
) -> TailRiskEstimate:
    """Estimate historical Value at Risk as a loss quantile."""

    clean = _clean_series(returns, minimum=1)
    _validate_tail_parameters(confidence, minimum_tail_observations)
    if quantile_method not in {"linear", "lower", "higher", "midpoint", "nearest"}:
        raise ValueError("unsupported quantile_method")
    losses = -clean.to_numpy(dtype=float)
    value = float(np.quantile(losses, confidence, method=quantile_method))
    return TailRiskEstimate(
        value=value,
        confidence=confidence,
        observations=len(clean),
        method="historical_var",
        warnings=_tail_warnings(len(clean), confidence, minimum_tail_observations),
        parameters={"quantile_method": quantile_method, "loss_convention": "positive"},
    )


def historical_expected_shortfall(
    returns: pd.Series,
    *,
    confidence: float = 0.95,
    minimum_tail_observations: int = 20,
) -> TailRiskEstimate:
    """Estimate finite-sample historical Expected Shortfall with boundary weighting."""

    clean = _clean_series(returns, minimum=1)
    _validate_tail_parameters(confidence, minimum_tail_observations)
    losses_descending = np.sort(-clean.to_numpy(dtype=float))[::-1]
    tail_mass = _tail_mass(len(losses_descending), confidence)
    whole = int(np.floor(tail_mass))
    fraction = tail_mass - whole
    value = float((losses_descending[:whole] / tail_mass).sum())
    if fraction > 0:
        value += (fraction / tail_mass) * float(losses_descending[whole])
    return TailRiskEstimate(
        value=value,
        confidence=confidence,
        observations=len(clean),
        method="historical_expected_shortfall",
        warnings=_tail_warnings(len(clean), confidence, minimum_tail_observations),
        parameters={
            "finite_sample_tail_mass": tail_mass,
            "boundary_weight": fraction,
            "loss_convention": "positive",
        },
    )


def gaussian_var(
    returns: pd.Series,
    *,
    confidence: float = 0.95,
    minimum_tail_observations: int = 20,
) -> TailRiskEstimate:
    """Estimate parametric Gaussian VaR from sample mean and volatility."""

    clean = _clean_series(returns, minimum=2)
    _validate_tail_parameters(confidence, minimum_tail_observations)
    mean = float(clean.mean())
    volatility = float(clean.std(ddof=1))
    z_score = float(norm.ppf(confidence))
    value = -mean + z_score * volatility
    return _gaussian_estimate(
        value=value,
        method="gaussian_var",
        confidence=confidence,
        observations=len(clean),
        mean=mean,
        volatility=volatility,
        z_score=z_score,
        minimum_tail_observations=minimum_tail_observations,
    )


def gaussian_expected_shortfall(
    returns: pd.Series,
    *,
    confidence: float = 0.95,
    minimum_tail_observations: int = 20,
) -> TailRiskEstimate:
    """Estimate parametric Gaussian Expected Shortfall under positive losses."""

    clean = _clean_series(returns, minimum=2)
    _validate_tail_parameters(confidence, minimum_tail_observations)
    mean = float(clean.mean())
    volatility = float(clean.std(ddof=1))
    z_score = float(norm.ppf(confidence))
    value = -mean + volatility * float(norm.pdf(z_score)) / (1.0 - confidence)
    return _gaussian_estimate(
        value=value,
        method="gaussian_expected_shortfall",
        confidence=confidence,
        observations=len(clean),
        mean=mean,
        volatility=volatility,
        z_score=z_score,
        minimum_tail_observations=minimum_tail_observations,
    )


def _gaussian_estimate(
    *,
    value: float,
    method: str,
    confidence: float,
    observations: int,
    mean: float,
    volatility: float,
    z_score: float,
    minimum_tail_observations: int,
) -> TailRiskEstimate:
    return TailRiskEstimate(
        value=value,
        confidence=confidence,
        observations=observations,
        method=method,
        warnings=_tail_warnings(observations, confidence, minimum_tail_observations),
        parameters={
            "sample_mean": mean,
            "sample_volatility": volatility,
            "z_score": z_score,
            "loss_convention": "positive",
        },
    )


def _tail_mass(observations: int, confidence: float) -> float:
    """Use the stated decimal confidence to preserve integral tail counts at boundaries."""
    return float(observations * (1 - Decimal(str(confidence))))


def _validate_tail_parameters(confidence: float, minimum_tail_observations: int) -> None:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if not isinstance(minimum_tail_observations, int) or minimum_tail_observations <= 0:
        raise ValueError("minimum_tail_observations must be a positive integer")


def _tail_warnings(
    observations: int,
    confidence: float,
    minimum_tail_observations: int,
) -> tuple[str, ...]:
    expected = _tail_mass(observations, confidence)
    if expected < minimum_tail_observations:
        return (
            f"only {expected:.3f} expected tail observations; "
            f"fewer than the configured minimum of {minimum_tail_observations}",
        )
    return ()
