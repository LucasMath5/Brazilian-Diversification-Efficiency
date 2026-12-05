"""Validated, reproducible experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigurationError(ValueError):
    """Raised when an experiment configuration is invalid."""


_REBALANCING_FREQUENCIES = {"buy_and_hold", "monthly", "quarterly", "annual"}


def _as_date(value: object, field_name: str) -> date:
    """Convert an ISO date-like value to :class:`datetime.date`."""

    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ConfigurationError(f"{field_name} must use YYYY-MM-DD format") from exc
    raise ConfigurationError(f"{field_name} must be a date or ISO date string")


def _as_tuple(value: object, field_name: str) -> tuple[Any, ...]:
    """Convert a non-string sequence to a tuple."""

    if not isinstance(value, (list, tuple)):
        raise ConfigurationError(f"{field_name} must be a list")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Parameters that fully describe a baseline diversification experiment."""

    start_date: date
    end_date: date
    equity_universe: str
    portfolio_sizes: tuple[int, ...]
    n_simulations: int
    random_seed: int
    risk_confidence_levels: tuple[float, ...]
    rolling_window_sizes: tuple[int, ...]
    rebalancing_frequency: str
    annualization_factor: int
    minimum_liquidity: float
    missing_data_threshold: float
    transaction_cost_bps: float

    def __post_init__(self) -> None:
        """Validate field values and cross-field consistency."""

        if self.start_date >= self.end_date:
            raise ConfigurationError("start_date must be earlier than end_date")
        if not isinstance(self.equity_universe, str) or not self.equity_universe.strip():
            raise ConfigurationError("equity_universe must be a nonempty string")
        self._validate_positive_integers(self.portfolio_sizes, "portfolio_sizes")
        if tuple(sorted(set(self.portfolio_sizes))) != self.portfolio_sizes:
            raise ConfigurationError("portfolio_sizes must be unique and strictly increasing")
        if not isinstance(self.n_simulations, int) or isinstance(self.n_simulations, bool):
            raise ConfigurationError("n_simulations must be an integer")
        if self.n_simulations <= 0:
            raise ConfigurationError("n_simulations must be positive")
        if not isinstance(self.random_seed, int) or isinstance(self.random_seed, bool):
            raise ConfigurationError("random_seed must be an integer")
        if self.random_seed < 0:
            raise ConfigurationError("random_seed cannot be negative")
        if not self.risk_confidence_levels:
            raise ConfigurationError("risk_confidence_levels cannot be empty")
        if any(
            not isinstance(level, (int, float))
            or isinstance(level, bool)
            or not 0.0 < float(level) < 1.0
            for level in self.risk_confidence_levels
        ):
            raise ConfigurationError("risk_confidence_levels must be numbers between 0 and 1")
        if len(set(self.risk_confidence_levels)) != len(self.risk_confidence_levels):
            raise ConfigurationError("risk_confidence_levels must be unique")
        self._validate_positive_integers(self.rolling_window_sizes, "rolling_window_sizes")
        if self.rebalancing_frequency not in _REBALANCING_FREQUENCIES:
            allowed = ", ".join(sorted(_REBALANCING_FREQUENCIES))
            raise ConfigurationError(f"rebalancing_frequency must be one of: {allowed}")
        if not isinstance(self.annualization_factor, int) or isinstance(
            self.annualization_factor, bool
        ):
            raise ConfigurationError("annualization_factor must be an integer")
        if self.annualization_factor <= 0:
            raise ConfigurationError("annualization_factor must be positive")
        self._validate_nonnegative_number(self.minimum_liquidity, "minimum_liquidity")
        if (
            not isinstance(self.missing_data_threshold, (int, float))
            or isinstance(self.missing_data_threshold, bool)
            or not 0.0 <= float(self.missing_data_threshold) < 1.0
        ):
            raise ConfigurationError("missing_data_threshold must be in [0, 1)")
        self._validate_nonnegative_number(self.transaction_cost_bps, "transaction_cost_bps")

    @staticmethod
    def _validate_positive_integers(values: tuple[int, ...], field_name: str) -> None:
        if not values:
            raise ConfigurationError(f"{field_name} cannot be empty")
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in values
        ):
            raise ConfigurationError(f"{field_name} must contain only positive integers")

    @staticmethod
    def _validate_nonnegative_number(value: float, field_name: str) -> None:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or (isinstance(value, float) and not isfinite(value))
            or value < 0
        ):
            raise ConfigurationError(f"{field_name} must be a finite nonnegative number")

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> ExperimentConfig:
        """Build and validate a configuration from parsed YAML or another mapping."""

        expected = {field.name for field in fields(cls)}
        supplied = set(values)
        missing = sorted(expected - supplied)
        unknown = sorted(supplied - expected)
        if missing:
            raise ConfigurationError(f"missing configuration fields: {', '.join(missing)}")
        if unknown:
            raise ConfigurationError(f"unknown configuration fields: {', '.join(unknown)}")

        normalized = dict(values)
        normalized["start_date"] = _as_date(values["start_date"], "start_date")
        normalized["end_date"] = _as_date(values["end_date"], "end_date")
        for field_name in (
            "portfolio_sizes",
            "risk_confidence_levels",
            "rolling_window_sizes",
        ):
            normalized[field_name] = _as_tuple(values[field_name], field_name)
        return cls(**normalized)  # type: ignore[arg-type]

    def to_mapping(self) -> dict[str, object]:
        """Return a serialization-friendly representation for experiment metadata."""

        return {
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "equity_universe": self.equity_universe,
            "portfolio_sizes": list(self.portfolio_sizes),
            "n_simulations": self.n_simulations,
            "random_seed": self.random_seed,
            "risk_confidence_levels": list(self.risk_confidence_levels),
            "rolling_window_sizes": list(self.rolling_window_sizes),
            "rebalancing_frequency": self.rebalancing_frequency,
            "annualization_factor": self.annualization_factor,
            "minimum_liquidity": self.minimum_liquidity,
            "missing_data_threshold": self.missing_data_threshold,
            "transaction_cost_bps": self.transaction_cost_bps,
        }


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an experiment configuration from a UTF-8 YAML file."""

    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigurationError(f"configuration file does not exist: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigurationError("configuration root must be a mapping")
    return ExperimentConfig.from_mapping(raw)
