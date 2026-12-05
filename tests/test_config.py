"""Tests for experiment configuration loading and validation."""

from datetime import date
from pathlib import Path

import pytest

from portfolio_diversification.config import ConfigurationError, ExperimentConfig, load_config


DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"


def valid_values() -> dict[str, object]:
    """Return a minimal valid configuration mapping."""

    return {
        "start_date": "2020-01-01",
        "end_date": "2021-01-01",
        "equity_universe": "custom",
        "portfolio_sizes": [1, 5, 10],
        "n_simulations": 100,
        "random_seed": 42,
        "risk_confidence_levels": [0.95, 0.99],
        "rolling_window_sizes": [126, 252],
        "rebalancing_frequency": "quarterly",
        "annualization_factor": 252,
        "minimum_liquidity": 0.0,
        "missing_data_threshold": 0.05,
        "transaction_cost_bps": 10.0,
    }


def test_load_default_configuration() -> None:
    config = load_config(DEFAULT_CONFIG)

    assert config.start_date == date(2010, 1, 1)
    assert config.risk_confidence_levels == (0.95, 0.99)
    assert config.to_mapping()["portfolio_sizes"] == [1, 2, 3, 5, 10, 15, 20, 30, 40, 50]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("end_date", "2019-01-01", "start_date must be earlier"),
        ("equity_universe", 123, "must be a nonempty string"),
        ("equity_universe", "  ", "must be a nonempty string"),
        ("portfolio_sizes", [1, 1], "unique and strictly increasing"),
        ("n_simulations", 0, "must be positive"),
        ("random_seed", -1, "cannot be negative"),
        ("risk_confidence_levels", [1.0], "between 0 and 1"),
        ("rolling_window_sizes", [0], "positive integers"),
        ("rebalancing_frequency", "weekly", "must be one of"),
        ("annualization_factor", 0, "must be positive"),
        ("minimum_liquidity", -1.0, "nonnegative"),
        ("minimum_liquidity", float("inf"), "finite nonnegative"),
        ("missing_data_threshold", 1.0, r"must be in \[0, 1\)"),
        ("transaction_cost_bps", -0.1, "nonnegative"),
        ("transaction_cost_bps", float("inf"), "finite nonnegative"),
        ("transaction_cost_bps", float("nan"), "finite nonnegative"),
    ],
)
def test_invalid_field_values(field: str, value: object, message: str) -> None:
    values = valid_values()
    values[field] = value

    with pytest.raises(ConfigurationError, match=message):
        ExperimentConfig.from_mapping(values)


def test_unknown_fields_are_rejected() -> None:
    values = valid_values()
    values["typo"] = True

    with pytest.raises(ConfigurationError, match="unknown configuration fields: typo"):
        ExperimentConfig.from_mapping(values)


def test_missing_fields_are_rejected() -> None:
    values = valid_values()
    del values["random_seed"]

    with pytest.raises(ConfigurationError, match="missing configuration fields: random_seed"):
        ExperimentConfig.from_mapping(values)
