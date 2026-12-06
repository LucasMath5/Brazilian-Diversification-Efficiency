"""Tests for checksummed local market-data caching."""

import json
from datetime import UTC, date, datetime

import pandas as pd
import pytest

from portfolio_diversification.data.cache import CacheError, MarketDataCache
from portfolio_diversification.data.market import (
    LocalMarketDataProvider,
    MarketDataBundle,
    MarketDataRequest,
)


class CountingProvider:
    """Deterministic provider used to observe cache hits."""

    name = "counting_provider"

    def __init__(self) -> None:
        self.calls = 0

    def fetch(self, request: MarketDataRequest) -> MarketDataBundle:
        self.calls += 1
        index = pd.to_datetime(["2024-01-01", "2024-01-02"])
        values = pd.DataFrame({"PETR4": [30.0, 31.0]}, index=index)
        benchmark = pd.Series([130_000.0, 131_000.0], index=index)
        return MarketDataBundle(
            prices=values,
            adjusted_prices=values - 0.5,
            volume=values * 1_000,
            benchmark_prices=benchmark,
            benchmark_adjusted_prices=benchmark - 10,
            corporate_actions=pd.DataFrame(columns=["date", "ticker", "dividends"]),
            metadata={"provider": self.name, "request_number": self.calls},
        )


def request() -> MarketDataRequest:
    return MarketDataRequest(
        tickers=("PETR4",),
        benchmark="^BVSP",
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 2),
    )


def test_repeated_request_uses_valid_cache(tmp_path) -> None:
    provider = CountingProvider()
    cache = MarketDataCache(
        tmp_path,
        clock=lambda: datetime(2025, 1, 2, 3, 4, 5, tzinfo=UTC),
    )

    first = cache.get_or_fetch(provider, request())
    second = cache.get_or_fetch(provider, request())

    assert provider.calls == 1
    pd.testing.assert_frame_equal(second.prices, first.prices, check_freq=False)
    assert second.benchmark_prices is not None
    assert second.benchmark_prices.iloc[-1] == 131_000.0
    valid, reason = cache.validate(provider.name, request())
    assert (valid, reason) == (True, "valid")

    manifest = json.loads(cache.manifest_path(provider.name, request()).read_text())
    assert manifest["created_at"] == "2025-01-02T03:04:05+00:00"
    assert manifest["request"]["start_date"] == "2024-01-01"
    assert manifest["provider_metadata"]["request_number"] == 1


def test_refresh_explicitly_retrieves_new_data(tmp_path) -> None:
    provider = CountingProvider()
    cache = MarketDataCache(tmp_path)

    cache.get_or_fetch(provider, request())
    refreshed = cache.get_or_fetch(provider, request(), refresh=True)

    assert provider.calls == 2
    assert refreshed.metadata["request_number"] == 2


def test_checksum_failure_invalidates_and_replaces_entry(tmp_path) -> None:
    provider = CountingProvider()
    cache = MarketDataCache(tmp_path)
    cache.get_or_fetch(provider, request())
    manifest_path = cache.manifest_path(provider.name, request())
    manifest = json.loads(manifest_path.read_text())
    prices_path = manifest_path.parent / manifest["files"]["prices"]["name"]
    prices_path.write_text("tampered", encoding="utf-8")

    valid, reason = cache.validate(provider.name, request())
    assert valid is False
    assert reason.startswith("checksum mismatch")

    cache.get_or_fetch(provider, request())
    assert provider.calls == 2
    assert cache.validate(provider.name, request()) == (True, "valid")


def test_local_cache_distinguishes_paths_and_content_revisions(tmp_path) -> None:
    cache = MarketDataCache(tmp_path / "cache")
    query = MarketDataRequest(("DEMO3",), date(2024, 1, 1), date(2024, 1, 3))
    manifests = []
    for filename, price in [("first.csv", 10), ("second.csv", 10), ("second.csv", 20)]:
        path = tmp_path / filename
        path.write_text(
            "date,ticker,price,adjusted_price,volume\n"
            f"2024-01-02,DEMO3,{price},{price},100\n",
            encoding="utf-8",
        )
        provider = LocalMarketDataProvider(path)
        result = cache.get_or_fetch(provider, query)
        assert result.prices.iloc[0, 0] == price
        assert result.metadata["source_path"] == str(path.resolve())
        manifest = cache.manifest_path(provider.name, query, source=provider.cache_source)
        assert json.loads(manifest.read_text())["source"] == provider.cache_source
        manifests.append(manifest)
    assert len(set(manifests)) == 3


@pytest.mark.parametrize("missing", [
    "prices", "adjusted_prices", "volume", "corporate_actions",
    "benchmark_prices", "benchmark_adjusted_prices",
])
def test_incomplete_manifest_is_rejected_then_rebuilt(tmp_path, missing) -> None:
    provider = CountingProvider()
    query = request()
    cache = MarketDataCache(tmp_path)
    cache.get_or_fetch(provider, query)
    path = cache.manifest_path(provider.name, query)
    manifest = json.loads(path.read_text())
    del manifest["files"][missing]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CacheError, match=f"missing required datasets: {missing}"):
        cache.load(provider.name, query)
    cache.get_or_fetch(provider, query)
    assert provider.calls == 2
    assert cache.validate(provider.name, query) == (True, "valid")
