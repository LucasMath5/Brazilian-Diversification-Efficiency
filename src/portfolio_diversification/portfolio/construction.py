"""Long-only, fully invested portfolio construction primitives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from portfolio_diversification.statistics import diagnose_matrix


def equal_weights(assets: Sequence[str]) -> pd.Series:
    """Return equal capital weights for unique asset labels."""

    labels = [str(asset).strip().upper() for asset in assets]
    if not labels or any(not label for label in labels):
        raise ValueError("assets must contain at least one nonempty label")
    if len(set(labels)) != len(labels):
        raise ValueError("assets must be unique")
    return pd.Series(1.0 / len(labels), index=labels, name="weight", dtype=float)


def validate_weights(
    weights: pd.Series,
    *,
    long_only: bool = True,
    tolerance: float = 1e-10,
) -> pd.Series:
    """Validate and return numeric, fully invested portfolio weights."""

    if not isinstance(weights, pd.Series) or weights.empty:
        raise ValueError("weights must be a nonempty pandas Series")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    if weights.index.has_duplicates:
        raise ValueError("weight labels must be unique")
    try:
        numeric = weights.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("weights must be numeric") from exc
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("weights must be finite")
    if long_only and bool(numeric.lt(-tolerance).any()):
        raise ValueError("long-only weights cannot be negative")
    if not np.isclose(float(numeric.sum()), 1.0, atol=tolerance, rtol=0.0):
        raise ValueError("weights must sum to one")
    numeric.name = weights.name or "weight"
    return numeric


def portfolio_returns(
    asset_returns: pd.DataFrame,
    weights: pd.Series,
    *,
    missing: str = "raise",
) -> pd.Series:
    """Aggregate simple returns with weights reset at the start of each period.

    Missing observations are never silently treated as zero. With ``missing='drop'``, dates with
    any unavailable constituent return are removed before aggregation.
    """

    if not isinstance(asset_returns, pd.DataFrame) or asset_returns.empty:
        raise ValueError("asset_returns must be a nonempty DataFrame")
    validated = validate_weights(weights)
    missing_assets = validated.index.difference(asset_returns.columns)
    extra_assets = asset_returns.columns.difference(validated.index)
    if len(missing_assets) or len(extra_assets):
        raise ValueError(
            "return columns and weight labels must match exactly; "
            f"missing={list(missing_assets)}, extra={list(extra_assets)}"
        )
    aligned = asset_returns.reindex(columns=validated.index).apply(pd.to_numeric)
    if any(pd.api.types.is_complex_dtype(dtype) for dtype in aligned.dtypes):
        raise ValueError("asset_returns must be real numbers")
    values = aligned.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any() or (values < -1.0).any():
        raise ValueError("observed simple returns must be finite and at least -1")
    if missing == "raise":
        if aligned.isna().any(axis=None):
            raise ValueError("asset_returns contain missing observations")
    elif missing == "drop":
        aligned = aligned.dropna(how="any")
    else:
        raise ValueError("missing must be 'raise' or 'drop'")
    result = aligned.dot(validated)
    result.name = "portfolio_return"
    return result


def portfolio_variance(weights: pd.Series, covariance: pd.DataFrame) -> float:
    """Calculate portfolio variance as ``w.T @ covariance @ w``."""

    validated = validate_weights(weights)
    _validate_covariance(covariance, validated.index)
    values = covariance.reindex(index=validated.index, columns=validated.index).to_numpy(
        dtype=float
    )
    vector = validated.to_numpy(dtype=float)
    variance = float(vector @ values @ vector)
    if variance < -1e-12:
        raise ValueError("covariance matrix implies a negative portfolio variance")
    return max(variance, 0.0)


def portfolio_volatility(weights: pd.Series, covariance: pd.DataFrame) -> float:
    """Return the nonnegative square root of portfolio variance."""

    return float(np.sqrt(portfolio_variance(weights, covariance)))


def issuer_exposure(
    weights: pd.Series,
    issuer_by_ticker: Mapping[str, str],
) -> pd.Series:
    """Aggregate share-class weights into issuer-level capital exposure."""

    validated = validate_weights(weights)
    identifiers = []
    for ticker in validated.index:
        issuer = issuer_by_ticker.get(ticker)
        if not isinstance(issuer, str) or not issuer.strip():
            raise ValueError(f"missing issuer identifier for {ticker}")
        identifiers.append(issuer.strip())
    issuers = pd.Index(identifiers, name="issuer_id")
    exposures = validated.groupby(issuers).sum().sort_index()
    exposures.name = "issuer_exposure"
    return exposures


def _validate_covariance(covariance: pd.DataFrame, labels: pd.Index) -> None:
    if not isinstance(covariance, pd.DataFrame) or covariance.empty:
        raise ValueError("covariance must be a nonempty DataFrame")
    if covariance.shape[0] != covariance.shape[1]:
        raise ValueError("covariance must be square")
    if not covariance.index.equals(covariance.columns):
        raise ValueError("covariance row and column labels must match")
    if set(covariance.index) != set(labels):
        raise ValueError("covariance labels and weight labels must match exactly")
    diagnostics = diagnose_matrix(covariance)
    if diagnostics.contains_missing:
        raise ValueError("covariance must contain only finite values")
    if not diagnostics.is_symmetric:
        raise ValueError("covariance must be symmetric")
    if not diagnostics.positive_semidefinite:
        raise ValueError("covariance must be positive semidefinite")
