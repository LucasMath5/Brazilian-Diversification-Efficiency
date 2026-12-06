"""Tests for provider-independent market-data ingestion."""

from datetime import date

import pandas as pd
import pytest

from portfolio_diversification.data.market import (
    LocalMarketDataProvider,
    MarketDataError,
    MarketDataRequest,
    YahooFinanceProvider,
)


def request() -> MarketDataRequest:
    return MarketDataRequest(
        tickers=("PETR4", "VALE3"),
        benchmark="^BVSP",
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 3),
    )


def test_request_normalization_and_validation() -> None:
    normalized = MarketDataRequest(
        tickers=(" petr4 ",),
        benchmark=" ^bvsp ",
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 2),
    )

    assert normalized.all_symbols == ("PETR4", "^BVSP")
    assert normalized.currency == "BRL"

    with pytest.raises(ValueError, match="benchmark must not also appear"):
        MarketDataRequest(
            tickers=("^BVSP",),
            benchmark="^BVSP",
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 2),
        )


def test_local_csv_loading_and_benchmark_separation(tmp_path) -> None:
    path = tmp_path / "market.csv"
    rows = []
    for ticker, base in (("PETR4", 30), ("VALE3", 60), ("^BVSP", 130_000)):
        for day in (1, 2):
            rows.append(
                {
                    "date": f"2024-01-0{day}",
                    "ticker": ticker,
                    "price": base + day,
                    "adjusted_price": base + day - 0.5,
                    "volume": 1_000 * day,
                    "dividends": 0.5 if ticker == "PETR4" and day == 2 else 0.0,
                    "stock_splits": 0.0,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)

    bundle = LocalMarketDataProvider(path).fetch(request())

    assert list(bundle.prices.columns) == ["PETR4", "VALE3"]
    assert bundle.benchmark_prices is not None
    assert bundle.benchmark_prices.iloc[0] == 130_001
    assert bundle.corporate_actions["ticker"].tolist() == ["PETR4"]
    assert bundle.metadata["currency"] == "BRL"


def test_local_provider_reports_unavailable_security(tmp_path) -> None:
    path = tmp_path / "market.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-01"],
            "ticker": ["PETR4"],
            "price": [30.0],
            "adjusted_price": [30.0],
            "volume": [100.0],
        }
    ).to_csv(path, index=False)

    with pytest.raises(MarketDataError, match=r"VALE3, \^BVSP"):
        LocalMarketDataProvider(path).fetch(request())


def test_yahoo_provider_uses_common_contract_without_network() -> None:
    index = pd.to_datetime(["2024-01-01", "2024-01-02"])
    columns = pd.MultiIndex.from_product(
        [["Close", "Adj Close", "Volume", "Dividends"], ["PETR4.SA", "VALE3.SA", "^BVSP"]]
    )
    raw = pd.DataFrame(1.0, index=index, columns=columns)
    raw.loc[index[0], ("Adj Close", "PETR4.SA")] = float("nan")
    captured: dict[str, object] = {}

    def download(symbols: list[str], **kwargs: object) -> pd.DataFrame:
        captured["symbols"] = symbols
        captured.update(kwargs)
        return raw

    bundle = YahooFinanceProvider(download=download).fetch(request())

    assert captured["symbols"] == ["PETR4.SA", "VALE3.SA", "^BVSP"]
    assert captured["auto_adjust"] is False
    assert list(bundle.adjusted_prices.columns) == ["PETR4", "VALE3"]
    assert bundle.benchmark_adjusted_prices is not None
    assert pd.isna(bundle.adjusted_prices.loc[index[0], "PETR4"])
    assert set(bundle.corporate_actions["ticker"]) == {"PETR4", "VALE3", "^BVSP"}


@pytest.mark.parametrize("missing_field", [True, False])
def test_yahoo_reports_missing_adjusted_prices(missing_field: bool) -> None:
    symbols = ["PETR4.SA", "VALE3.SA", "^BVSP"]
    fields = ["Close", "Volume"] if missing_field else ["Close", "Volume", "Adj Close"]
    raw = pd.DataFrame(10.0, index=[0], columns=pd.MultiIndex.from_product([fields, symbols]))
    if not missing_field:
        raw[("Adj Close", "VALE3.SA")] = float("nan")
    with pytest.raises(MarketDataError, match="no adjusted prices for: .*VALE3"):
        YahooFinanceProvider(download=lambda *args, **kwargs: raw).fetch(request())


def test_qualified_symbol_is_preserved_for_single_ticker() -> None:
    def download(symbols: list[str], **kwargs: object) -> pd.DataFrame:
        assert symbols == ["PETR4.SA"]
        return pd.DataFrame({"Close": [30.0], "Adj Close": [28.0], "Volume": [100]})

    query = MarketDataRequest(("PETR4.SA",), date(2024, 1, 1), date(2024, 1, 3))
    result = YahooFinanceProvider(download=download).fetch(query)
    assert result.adjusted_prices["PETR4.SA"].tolist() == [28.0]
