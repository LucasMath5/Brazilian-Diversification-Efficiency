"""Tests for auditable market-data validation and preprocessing."""

import json

import numpy as np
import pandas as pd
import pytest

from portfolio_diversification.data.quality import DataQualityError, validate_and_preprocess


def test_nonpositive_missing_and_short_histories_are_reported() -> None:
    dates = pd.date_range("2024-01-01", periods=4)
    prices = pd.DataFrame(
        {
            "GOOD3": [10.0, 10.0, 11.0, 12.0],
            "BAD4": [20.0, 0.0, 21.0, 22.0],
            "SHORT3": [np.nan, np.nan, np.nan, 5.0],
        },
        index=dates,
    )

    result = validate_and_preprocess(
        prices,
        minimum_observations=2,
        missing_data_threshold=0.20,
    )

    assert list(result.prices.columns) == ["GOOD3"]
    assert result.report.tickers["GOOD3"].zero_returns == 1
    assert result.report.tickers["BAD4"].nonpositive_prices == 1
    assert "missing fraction" in result.report.excluded_tickers["BAD4"]
    assert "insufficient history" in result.report.excluded_tickers["SHORT3"]


def test_large_returns_are_flagged_but_retained() -> None:
    prices = pd.DataFrame(
        {"EVENT3": [10.0, 20.0, 19.0]},
        index=pd.date_range("2024-01-01", periods=3),
    )

    result = validate_and_preprocess(prices, large_return_threshold=0.50)

    assert result.prices.iloc[1, 0] == 20.0
    assert result.report.tickers["EVENT3"].large_return_flags == 1
    assert result.report.warnings[0].endswith("retained")


def test_invalid_prices_are_counted_by_cause_and_ticker() -> None:
    prices = pd.DataFrame(
        {"A": [10, np.inf, "error", -np.inf, None, 11], "B": ["12"] * 6},
        index=pd.date_range("2024-01-02", periods=6),
    )
    result = validate_and_preprocess(prices, missing_data_threshold=0.7)
    stats = result.report.tickers["A"]
    assert (stats.observations, stats.missing_observations) == (2, 4)
    assert (stats.infinite_prices, stats.nonnumeric_prices, stats.nonpositive_prices) == (2, 1, 0)
    assert stats.large_return_flags == 0
    assert result.prices["A"].iloc[1:5].isna().all()
    assert result.report.tickers["B"].nonnumeric_prices == 0
    assert result.report.tickers["B"].zero_returns == 5
    assert "A: converted 1 nonnumeric prices to missing" in result.report.transformations
    assert "A: converted 2 infinite prices to missing" in result.report.transformations


@pytest.mark.parametrize("bad_date", [None, pd.NaT, "invalid"])
def test_undated_rows_are_rejected_before_duplicate_handling(bad_date) -> None:
    prices = pd.DataFrame(
        {"A": [10, 11, 10]}, index=["2024-01-02", bad_date, "2024-01-02"]
    )
    with pytest.raises(DataQualityError, match="prices index contains missing or invalid dates at rows: 2"):
        validate_and_preprocess(prices)


def test_compatible_duplicate_dates_are_collapsed() -> None:
    prices = pd.DataFrame(
        {"TEST3": [10.0, 10.0, 11.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
    )

    result = validate_and_preprocess(prices)

    assert len(result.prices) == 2
    assert result.report.duplicate_dates_collapsed == 1


def test_conflicting_duplicate_dates_raise() -> None:
    prices = pd.DataFrame(
        {"TEST3": [10.0, 10.5, 11.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
    )

    with pytest.raises(DataQualityError, match="conflicting duplicate observations"):
        validate_and_preprocess(prices)


def test_quality_report_can_be_exported(tmp_path) -> None:
    prices = pd.DataFrame(
        {"TEST3": [10.0, 11.0]},
        index=pd.date_range("2024-01-01", periods=2),
    )
    result = validate_and_preprocess(prices)
    path = tmp_path / "quality.json"

    result.report.write_json(path)

    exported = json.loads(path.read_text(encoding="utf-8"))
    assert exported["eligible_tickers"] == ["TEST3"]
    assert exported["tickers"]["TEST3"]["observations"] == 2
