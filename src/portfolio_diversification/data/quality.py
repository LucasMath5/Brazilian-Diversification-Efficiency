"""Auditable validation and preprocessing of daily equity prices."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class DataQualityError(ValueError):
    """Raised when a dataset cannot be safely normalized."""


@dataclass(frozen=True, slots=True)
class TickerQuality:
    """Diagnostics and eligibility decision for one ticker."""

    observations: int
    missing_observations: int
    missing_fraction: float
    nonpositive_prices: int
    nonnumeric_prices: int
    infinite_prices: int
    zero_returns: int
    large_return_flags: int
    longest_missing_run: int
    zero_volume_days: int
    first_observation: str | None
    last_observation: str | None
    excluded_reason: str | None = None


@dataclass(slots=True)
class DataQualityReport:
    """Machine-readable account of all checks, exclusions, and transformations."""

    input_rows: int
    output_rows: int
    duplicate_dates_collapsed: int
    corporate_action_rows: int
    eligible_tickers: list[str]
    excluded_tickers: dict[str, str]
    transformations: list[str]
    warnings: list[str]
    tickers: dict[str, TickerQuality] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report mapping."""

        return asdict(self)

    def write_json(self, path: str | Path) -> None:
        """Write a stable UTF-8 data-quality report."""

        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


@dataclass(slots=True)
class PreprocessingResult:
    """Validated aligned observations and the associated audit report."""

    prices: pd.DataFrame
    volume: pd.DataFrame | None
    report: DataQualityReport


def validate_and_preprocess(
    prices: pd.DataFrame,
    *,
    volume: pd.DataFrame | None = None,
    corporate_actions: pd.DataFrame | None = None,
    minimum_observations: int = 2,
    missing_data_threshold: float = 0.05,
    large_return_threshold: float = 0.50,
) -> PreprocessingResult:
    """Validate prices, exclude ineligible tickers, and retain auditable diagnostics.

    Nonnumeric, infinite, and nonpositive prices are converted to missing values.
    Conversion counts refer to input cells before compatible rows are merged for
    nonnumeric and infinite values. Large simple returns are flagged but are
    never removed. Missingness is measured against dates present anywhere in the input dataset;
    exchange-holiday inference requires a separate official trading calendar.
    """

    _validate_parameters(minimum_observations, missing_data_threshold, large_return_threshold)
    transformations: list[str] = []
    normalized, duplicate_count, price_issues = _normalize_frame(prices, "prices", transformations)
    normalized_volume = None
    if volume is not None:
        normalized_volume, _, _ = _normalize_frame(volume, "volume", transformations)
        normalized_volume = normalized_volume.reindex(
            index=normalized.index,
            columns=normalized.columns,
        )

    nonpositive_mask = normalized.le(0) & normalized.notna()
    clean = normalized.mask(nonpositive_mask)
    diagnostics: dict[str, TickerQuality] = {}
    excluded: dict[str, str] = {}
    warnings: list[str] = []
    if duplicate_count:
        transformations.append(f"collapsed {duplicate_count} compatible duplicate date rows")
    nonpositive_total = int(nonpositive_mask.sum().sum())
    if nonpositive_total:
        transformations.append(f"converted {nonpositive_total} nonpositive prices to missing")

    for ticker in clean.columns:
        series = clean[ticker]
        observations = int(series.notna().sum())
        missing = int(series.isna().sum())
        missing_fraction = float(missing / len(series)) if len(series) else 1.0
        returns = series.pct_change(fill_method=None)
        zero_returns = int(returns.eq(0).sum())
        large_returns = int(returns.abs().gt(large_return_threshold).sum())
        if large_returns:
            warnings.append(
                f"{ticker}: {large_returns} returns exceed the diagnostic threshold; retained"
            )
        reason = _exclusion_reason(
            observations=observations,
            missing_fraction=missing_fraction,
            minimum_observations=minimum_observations,
            missing_data_threshold=missing_data_threshold,
        )
        if reason:
            excluded[ticker] = reason
        valid = series.dropna()
        zero_volume = (
            int(normalized_volume[ticker].eq(0).sum())
            if normalized_volume is not None
            else 0
        )
        diagnostics[ticker] = TickerQuality(
            observations=observations,
            missing_observations=missing,
            missing_fraction=missing_fraction,
            nonpositive_prices=int(nonpositive_mask[ticker].sum()),
            nonnumeric_prices=int(price_issues.at[ticker, "nonnumeric"]),
            infinite_prices=int(price_issues.at[ticker, "infinite"]),
            zero_returns=zero_returns,
            large_return_flags=large_returns,
            longest_missing_run=_longest_true_run(series.isna().to_numpy()),
            zero_volume_days=zero_volume,
            first_observation=_date_string(valid.index.min()) if not valid.empty else None,
            last_observation=_date_string(valid.index.max()) if not valid.empty else None,
            excluded_reason=reason,
        )

    eligible = [ticker for ticker in clean.columns if ticker not in excluded]
    output = clean.loc[:, eligible]
    output_volume = (
        normalized_volume.loc[:, eligible] if normalized_volume is not None else None
    )
    action_rows = 0 if corporate_actions is None else len(corporate_actions)
    if action_rows:
        warnings.append(
            "corporate actions were reported but not used to alter prices; provide adjusted prices"
        )
    if not output.empty and output.isna().any().any():
        warnings.append(
            "eligible prices still contain missing observations; downstream policy must be explicit"
        )
    report = DataQualityReport(
        input_rows=len(prices),
        output_rows=len(output),
        duplicate_dates_collapsed=duplicate_count,
        corporate_action_rows=action_rows,
        eligible_tickers=eligible,
        excluded_tickers=excluded,
        transformations=transformations,
        warnings=warnings,
        tickers=diagnostics,
    )
    return PreprocessingResult(prices=output, volume=output_volume, report=report)


def _validate_parameters(
    minimum_observations: int,
    missing_data_threshold: float,
    large_return_threshold: float,
) -> None:
    if not isinstance(minimum_observations, int) or minimum_observations <= 0:
        raise ValueError("minimum_observations must be a positive integer")
    if not 0 <= missing_data_threshold < 1:
        raise ValueError("missing_data_threshold must be in [0, 1)")
    if large_return_threshold <= 0:
        raise ValueError("large_return_threshold must be positive")


def _normalize_frame(
    frame: pd.DataFrame, name: str, transformations: list[str]
) -> tuple[pd.DataFrame, int, pd.DataFrame]:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataQualityError(f"{name} must be a nonempty DataFrame")
    try:
        index = pd.to_datetime(frame.index, errors="coerce")
    except (TypeError, ValueError) as exc:
        raise DataQualityError(f"{name} index must contain valid dates") from exc
    invalid_rows = np.flatnonzero(index.isna()) + 1
    if invalid_rows.size:
        positions = ", ".join(map(str, invalid_rows))
        raise DataQualityError(f"{name} index contains missing or invalid dates at rows: {positions}")
    normalized = frame.copy()
    normalized.index = index
    normalized.columns = [str(column).strip().upper() for column in normalized.columns]
    if any(not column for column in normalized.columns):
        raise DataQualityError(f"{name} has an empty ticker column")
    if normalized.columns.duplicated().any():
        duplicate_columns = sorted(set(normalized.columns[normalized.columns.duplicated()]))
        raise DataQualityError(f"{name} has duplicate tickers: {', '.join(duplicate_columns)}")
    numeric = normalized.apply(pd.to_numeric, errors="coerce")
    infinite = numeric.isin([np.inf, -np.inf])
    issues = pd.DataFrame({
        "nonnumeric": (normalized.notna() & numeric.isna()).sum(),
        "infinite": infinite.sum(),
    })
    for cause, counts in issues.items():
        for ticker, count in counts[counts > 0].items():
            transformations.append(f"{ticker}: converted {count} {cause} {name} to missing")
    normalized = numeric.mask(infinite)
    duplicate_count = len(normalized.index) - normalized.index.nunique()
    if duplicate_count:
        normalized = _collapse_compatible_duplicates(normalized, name)
    return normalized.sort_index(), duplicate_count, issues


def _collapse_compatible_duplicates(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    rows: list[pd.Series] = []
    dates: list[pd.Timestamp] = []
    for timestamp, group in frame.groupby(level=0, sort=True):
        conflicts = [column for column in group if group[column].dropna().nunique() > 1]
        if conflicts:
            raise DataQualityError(
                f"{name} has conflicting duplicate observations on {timestamp.date()}: "
                + ", ".join(conflicts)
            )
        rows.append(group.bfill().iloc[0])
        dates.append(pd.Timestamp(timestamp))
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates), columns=frame.columns)


def _exclusion_reason(
    *,
    observations: int,
    missing_fraction: float,
    minimum_observations: int,
    missing_data_threshold: float,
) -> str | None:
    if observations < minimum_observations:
        return f"insufficient history: {observations} < {minimum_observations} observations"
    if missing_fraction > missing_data_threshold:
        return (
            f"missing fraction {missing_fraction:.6f} exceeds threshold "
            f"{missing_data_threshold:.6f}"
        )
    return None


def _longest_true_run(values: np.ndarray[Any, np.dtype[np.bool_]]) -> int:
    longest = 0
    current = 0
    for value in values:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _date_string(value: object) -> str:
    return pd.Timestamp(value).date().isoformat()
