"""Provider-independent historical market-data ingestion."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import pandas as pd


class MarketDataError(RuntimeError):
    """Raised when requested historical market data cannot be supplied."""


@dataclass(frozen=True, slots=True)
class MarketDataRequest:
    """A normalized request for daily security and benchmark observations."""

    tickers: tuple[str, ...]
    start_date: date
    end_date: date
    benchmark: str | None = None
    currency: str = "BRL"

    def __post_init__(self) -> None:
        normalized = tuple(ticker.strip().upper() for ticker in self.tickers)
        if not normalized or any(not ticker for ticker in normalized):
            raise ValueError("tickers must contain at least one nonempty symbol")
        if len(set(normalized)) != len(normalized):
            raise ValueError("tickers must be unique")
        if self.start_date >= self.end_date:
            raise ValueError("start_date must be earlier than end_date")
        benchmark = self.benchmark.strip().upper() if self.benchmark else None
        if benchmark in normalized:
            raise ValueError("benchmark must not also appear in tickers")
        if not self.currency.strip():
            raise ValueError("currency cannot be empty")
        object.__setattr__(self, "tickers", normalized)
        object.__setattr__(self, "benchmark", benchmark)
        object.__setattr__(self, "currency", self.currency.strip().upper())

    @property
    def all_symbols(self) -> tuple[str, ...]:
        """Return equity tickers followed by the optional benchmark symbol."""

        return self.tickers + ((self.benchmark,) if self.benchmark else ())


@dataclass(slots=True)
class MarketDataBundle:
    """Historical observations returned by any supported provider."""

    prices: pd.DataFrame
    adjusted_prices: pd.DataFrame
    volume: pd.DataFrame
    benchmark_prices: pd.Series | None = None
    benchmark_adjusted_prices: pd.Series | None = None
    corporate_actions: pd.DataFrame = field(default_factory=pd.DataFrame)
    metadata: dict[str, Any] = field(default_factory=dict)


class MarketDataProvider(Protocol):
    """Interface implemented by remote and local historical-data providers."""

    @property
    def name(self) -> str:
        """Return the stable provider identifier."""

    def fetch(self, request: MarketDataRequest) -> MarketDataBundle:
        """Return data for a validated request or raise :class:`MarketDataError`."""


class LocalMarketDataProvider:
    """Load reproducible long-format observations from CSV or Parquet."""

    REQUIRED_COLUMNS = {"date", "ticker", "price", "adjusted_price", "volume"}
    ACTION_COLUMNS = ("dividends", "stock_splits")

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @property
    def name(self) -> str:
        return "local"

    @property
    def cache_source(self) -> dict[str, str]:
        """Identify the local dataset by its absolute path and content digest."""
        path = self.path.resolve()
        try:
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError as exc:
            raise MarketDataError(f"cannot read local market-data file: {path}") from exc
        return {"path": str(path), "sha256": digest}

    def fetch(self, request: MarketDataRequest) -> MarketDataBundle:
        frame = self._read()
        missing_columns = sorted(self.REQUIRED_COLUMNS - set(frame.columns))
        if missing_columns:
            raise MarketDataError(
                f"local dataset is missing columns: {', '.join(missing_columns)}"
            )
        try:
            frame["date"] = pd.to_datetime(frame["date"], errors="raise")
        except (ValueError, TypeError) as exc:
            raise MarketDataError("local dataset contains invalid dates") from exc
        frame["ticker"] = frame["ticker"].astype(str).str.strip().str.upper()
        start = pd.Timestamp(request.start_date)
        end = pd.Timestamp(request.end_date)
        frame = frame.loc[
            frame["ticker"].isin(request.all_symbols)
            & frame["date"].between(start, end, inclusive="both")
        ].copy()
        self._raise_for_missing_symbols(frame, request.all_symbols)

        prices = self._pivot(frame, "price", request.all_symbols)
        adjusted = self._pivot(frame, "adjusted_price", request.all_symbols)
        volume = self._pivot(frame, "volume", request.all_symbols)
        actions = self._actions(frame)
        return _separate_benchmark(
            prices=prices,
            adjusted_prices=adjusted,
            volume=volume,
            actions=actions,
            request=request,
            metadata={
                "provider": self.name,
                "source_path": str(self.path.resolve()),
                "currency": request.currency,
                "start_date": request.start_date.isoformat(),
                "end_date": request.end_date.isoformat(),
            },
        )

    def _read(self) -> pd.DataFrame:
        if not self.path.is_file():
            raise MarketDataError(f"local market-data file does not exist: {self.path}")
        suffix = self.path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(self.path)
        if suffix in {".parquet", ".pq"}:
            return pd.read_parquet(self.path)
        raise MarketDataError("local market-data file must be CSV or Parquet")

    @staticmethod
    def _raise_for_missing_symbols(frame: pd.DataFrame, symbols: tuple[str, ...]) -> None:
        available = set(frame["ticker"].unique())
        missing = [symbol for symbol in symbols if symbol not in available]
        if missing:
            raise MarketDataError(
                "no observations in the requested period for: " + ", ".join(missing)
            )

    @staticmethod
    def _pivot(frame: pd.DataFrame, value: str, symbols: tuple[str, ...]) -> pd.DataFrame:
        if frame.duplicated(["date", "ticker"]).any():
            raise MarketDataError("local dataset has duplicate date-ticker observations")
        return (
            frame.pivot(index="date", columns="ticker", values=value)
            .sort_index()
            .reindex(columns=list(symbols))
            .rename_axis(columns=None)
        )

    def _actions(self, frame: pd.DataFrame) -> pd.DataFrame:
        columns = [column for column in self.ACTION_COLUMNS if column in frame.columns]
        if not columns:
            return pd.DataFrame(columns=["date", "ticker", *self.ACTION_COLUMNS])
        actions = frame.loc[:, ["date", "ticker", *columns]].copy()
        return actions.loc[actions[columns].fillna(0).ne(0).any(axis=1)].reset_index(drop=True)


class YahooFinanceProvider:
    """Retrieve Yahoo Finance observations through the optional ``yfinance`` package."""

    def __init__(self, download: Callable[..., pd.DataFrame] | None = None) -> None:
        self._download = download

    @property
    def name(self) -> str:
        return "yahoo_finance"

    def fetch(self, request: MarketDataRequest) -> MarketDataBundle:
        # Only bare B3 trading codes need an exchange suffix. Keep qualified
        # symbols and index identifiers such as ^BVSP as supplied.
        yahoo_symbols = {
            (f"{symbol}.SA" if re.fullmatch(r"[A-Z][A-Z0-9]{3}[0-9]{1,2}", symbol) else symbol):
            symbol for symbol in request.all_symbols
        }
        if len(yahoo_symbols) != len(request.all_symbols):
            raise MarketDataError("multiple requested symbols resolve to the same Yahoo ticker")
        download = self._download or self._load_download_function()
        try:
            raw = download(
                list(yahoo_symbols),
                start=request.start_date.isoformat(),
                end=(request.end_date + pd.Timedelta(days=1)).isoformat(),
                auto_adjust=False,
                actions=True,
                progress=False,
                group_by="column",
            )
        except Exception as exc:  # provider exceptions are not stable across yfinance versions
            raise MarketDataError(f"Yahoo Finance request failed: {exc}") from exc
        if not isinstance(raw, pd.DataFrame) or raw.empty:
            raise MarketDataError("Yahoo Finance returned no observations")
        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw.rename(columns=yahoo_symbols, level=1)

        prices = _yahoo_field(raw, "Close", request.all_symbols)
        adjusted = _yahoo_field(raw, "Adj Close", request.all_symbols, required=False)
        adjusted = adjusted.reindex(columns=list(request.all_symbols))
        volume = _yahoo_field(raw, "Volume", request.all_symbols)
        available = {
            symbol
            for symbol in request.all_symbols
            if symbol in prices and prices[symbol].notna().any()
        }
        missing = [symbol for symbol in request.all_symbols if symbol not in available]
        if missing:
            raise MarketDataError("Yahoo Finance has no prices for: " + ", ".join(missing))
        actions = _yahoo_actions(raw, request.all_symbols)
        return _separate_benchmark(
            prices=prices,
            adjusted_prices=adjusted,
            volume=volume,
            actions=actions,
            request=request,
            metadata={
                "provider": self.name,
                "currency": request.currency,
                "start_date": request.start_date.isoformat(),
                "end_date": request.end_date.isoformat(),
                "auto_adjust": False,
            },
        )

    @staticmethod
    def _load_download_function() -> Callable[..., pd.DataFrame]:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise MarketDataError(
                "Yahoo Finance support requires the optional yfinance dependency"
            ) from exc
        return yf.download


def _yahoo_field(
    frame: pd.DataFrame,
    field_name: str,
    symbols: tuple[str, ...],
    *,
    required: bool = True,
) -> pd.DataFrame:
    if isinstance(frame.columns, pd.MultiIndex):
        if field_name not in frame.columns.get_level_values(0):
            if required:
                raise MarketDataError(f"Yahoo Finance response is missing {field_name}")
            return pd.DataFrame(index=frame.index)
        result = frame[field_name].copy()
    elif field_name in frame.columns and len(symbols) == 1:
        result = frame[[field_name]].rename(columns={field_name: symbols[0]})
    else:
        if required:
            raise MarketDataError(f"Yahoo Finance response is missing {field_name}")
        return pd.DataFrame(index=frame.index)
    if isinstance(result, pd.Series):
        result = result.to_frame(name=symbols[0])
    return result.reindex(columns=list(symbols)).sort_index().rename_axis(columns=None)


def _yahoo_actions(frame: pd.DataFrame, symbols: tuple[str, ...]) -> pd.DataFrame:
    records: list[pd.DataFrame] = []
    for source_name, target_name in (("Dividends", "dividends"), ("Stock Splits", "stock_splits")):
        values = _yahoo_field(frame, source_name, symbols, required=False)
        if values.empty:
            continue
        long = values.stack(future_stack=True).rename(target_name).reset_index()
        long.columns = ["date", "ticker", target_name]
        records.append(long.loc[long[target_name].fillna(0).ne(0)])
    if not records:
        return pd.DataFrame(columns=["date", "ticker", "dividends", "stock_splits"])
    actions = records[0]
    for record in records[1:]:
        actions = actions.merge(record, on=["date", "ticker"], how="outer")
    return actions.sort_values(["date", "ticker"]).reset_index(drop=True)


def _separate_benchmark(
    *,
    prices: pd.DataFrame,
    adjusted_prices: pd.DataFrame,
    volume: pd.DataFrame,
    actions: pd.DataFrame,
    request: MarketDataRequest,
    metadata: dict[str, Any],
) -> MarketDataBundle:
    missing_adjusted = adjusted_prices.columns[adjusted_prices.isna().all()].tolist()
    if missing_adjusted:
        raise MarketDataError("no adjusted prices for: " + ", ".join(missing_adjusted))
    benchmark_prices = prices[request.benchmark].copy() if request.benchmark else None
    benchmark_adjusted = (
        adjusted_prices[request.benchmark].copy() if request.benchmark else None
    )
    equity_columns = list(request.tickers)
    return MarketDataBundle(
        prices=prices.reindex(columns=equity_columns),
        adjusted_prices=adjusted_prices.reindex(columns=equity_columns),
        volume=volume.reindex(columns=equity_columns),
        benchmark_prices=benchmark_prices,
        benchmark_adjusted_prices=benchmark_adjusted,
        corporate_actions=actions,
        metadata=metadata,
    )
