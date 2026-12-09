"""Covariance and correlation estimators with numerical diagnostics.

Listwise deletion uses the same aligned observations for every matrix element and therefore
preserves the usual sample-covariance geometry. Pairwise deletion can retain more observations for
each pair, but the resulting matrix is not guaranteed to be positive semidefinite. Callers must
record the missing-data policy and inspect diagnostics before portfolio variance calculations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

MissingPolicy = Literal["listwise", "pairwise"]
CorrelationMethod = Literal["pearson", "spearman"]


@dataclass(frozen=True, slots=True)
class MatrixDiagnostics:
    """Structural and numerical properties of a covariance-like matrix."""

    is_square: bool
    labels_match: bool
    is_symmetric: bool
    contains_missing: bool
    positive_semidefinite: bool | None
    minimum_eigenvalue: float | None
    condition_number: float | None
    rank: int | None
    unit_diagonal: bool | None


def sample_covariance(
    returns: pd.DataFrame,
    *,
    missing: MissingPolicy = "listwise",
    minimum_periods: int = 2,
    annualization_factor: float = 1.0,
) -> pd.DataFrame:
    """Estimate the sample covariance matrix using an explicit missing-data policy."""

    clean = _prepare_returns(returns, missing)
    _validate_minimum_periods(minimum_periods)
    _validate_annualization(annualization_factor)
    matrix = clean.cov(min_periods=minimum_periods) * annualization_factor
    return matrix.reindex(index=returns.columns, columns=returns.columns)


def correlation_matrix(
    returns: pd.DataFrame,
    *,
    method: CorrelationMethod = "pearson",
    missing: MissingPolicy = "listwise",
    minimum_periods: int = 2,
) -> pd.DataFrame:
    """Estimate Pearson or Spearman correlation with explicit observation alignment."""

    _validate_method(method)
    clean = _prepare_returns(returns, missing)
    _validate_minimum_periods(minimum_periods)
    matrix = clean.corr(method=method, min_periods=minimum_periods)
    return matrix.reindex(index=returns.columns, columns=returns.columns)


def rolling_covariance(
    returns: pd.DataFrame,
    *,
    window: int,
    step: int = 1,
    missing: MissingPolicy = "listwise",
    minimum_periods: int | None = None,
    annualization_factor: float = 1.0,
) -> dict[object, pd.DataFrame]:
    """Estimate trailing covariance on a unique, increasing observation index."""

    _validate_annualization(annualization_factor)
    return _rolling_matrices(
        returns,
        window=window,
        step=step,
        missing=missing,
        minimum_periods=minimum_periods,
        estimator=lambda sample, periods: sample_covariance(
            sample,
            missing=missing,
            minimum_periods=periods,
            annualization_factor=annualization_factor,
        ),
    )


def rolling_correlation(
    returns: pd.DataFrame,
    *,
    window: int,
    step: int = 1,
    method: CorrelationMethod = "pearson",
    missing: MissingPolicy = "listwise",
    minimum_periods: int | None = None,
) -> dict[object, pd.DataFrame]:
    """Estimate trailing correlation on a unique, increasing observation index."""

    _validate_method(method)
    return _rolling_matrices(
        returns,
        window=window,
        step=step,
        missing=missing,
        minimum_periods=minimum_periods,
        estimator=lambda sample, periods: correlation_matrix(
            sample,
            method=method,
            missing=missing,
            minimum_periods=periods,
        ),
    )


def diagnose_matrix(
    matrix: pd.DataFrame,
    *,
    expect_correlation: bool = False,
    tolerance: float = 1e-10,
) -> MatrixDiagnostics:
    """Inspect symmetry, missingness, eigenvalues, rank, and conditioning."""

    if not isinstance(matrix, pd.DataFrame):
        raise TypeError("matrix must be a pandas DataFrame")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    rows, columns = matrix.shape
    is_square = rows == columns
    labels_match = is_square and matrix.index.equals(matrix.columns)
    values = matrix.to_numpy(dtype=float)
    contains_missing = not np.isfinite(values).all()
    is_symmetric = bool(
        is_square
        and not contains_missing
        and np.allclose(values, values.T, atol=tolerance, rtol=0.0)
    )
    unit_diagonal = None
    if expect_correlation and is_square and not contains_missing:
        unit_diagonal = bool(
            np.allclose(np.diag(values), 1.0, atol=tolerance, rtol=0.0)
        )
    if not is_symmetric:
        return MatrixDiagnostics(
            is_square=is_square,
            labels_match=labels_match,
            is_symmetric=False,
            contains_missing=contains_missing,
            positive_semidefinite=None,
            minimum_eigenvalue=None,
            condition_number=None,
            rank=None,
            unit_diagonal=unit_diagonal,
        )
    eigenvalues = np.linalg.eigvalsh(values)
    minimum_eigenvalue = float(eigenvalues.min())
    return MatrixDiagnostics(
        is_square=True,
        labels_match=labels_match,
        is_symmetric=True,
        contains_missing=False,
        positive_semidefinite=minimum_eigenvalue >= -tolerance,
        minimum_eigenvalue=minimum_eigenvalue,
        condition_number=float(np.linalg.cond(values)),
        rank=int(np.linalg.matrix_rank(values, tol=tolerance)),
        unit_diagonal=unit_diagonal,
    )


def _prepare_returns(returns: pd.DataFrame, missing: MissingPolicy) -> pd.DataFrame:
    _validate_returns(returns, missing)
    return returns.dropna(how="any") if missing == "listwise" else returns


def _validate_returns(returns: pd.DataFrame, missing: MissingPolicy) -> None:
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("returns must be a nonempty DataFrame")
    if returns.shape[1] == 0:
        raise ValueError("returns must contain at least one asset")
    if returns.columns.duplicated().any():
        raise ValueError("returns must have unique asset columns")
    if missing not in {"listwise", "pairwise"}:
        raise ValueError("missing must be 'listwise' or 'pairwise'")


def _validate_method(method: CorrelationMethod) -> None:
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'")


def _validate_minimum_periods(minimum_periods: int) -> None:
    if not isinstance(minimum_periods, int) or minimum_periods < 2:
        raise ValueError("minimum_periods must be an integer of at least 2")


def _validate_annualization(annualization_factor: float) -> None:
    if not np.isfinite(annualization_factor) or annualization_factor <= 0:
        raise ValueError("annualization_factor must be finite and positive")


def _rolling_matrices(
    returns: pd.DataFrame,
    *,
    window: int,
    step: int,
    missing: MissingPolicy,
    minimum_periods: int | None,
    estimator: Callable[[pd.DataFrame, int], pd.DataFrame],
) -> dict[object, pd.DataFrame]:
    _validate_returns(returns, missing)
    if not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError("rolling estimates require a unique, increasing observation index")
    if not isinstance(window, int) or window < 2:
        raise ValueError("window must be an integer of at least 2")
    if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
        raise ValueError("step must be a positive integer")
    periods = window if minimum_periods is None else minimum_periods
    _validate_minimum_periods(periods)
    if periods > window:
        raise ValueError("minimum_periods cannot exceed window")
    output: dict[object, pd.DataFrame] = {}
    for end in range(window, len(returns) + 1, step):
        sample = returns.iloc[end - window : end]
        output[returns.index[end - 1]] = estimator(sample, periods)
    return output
