"""Validated local caching for historical market-data bundles."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from portfolio_diversification.data.market import (
    MarketDataBundle,
    MarketDataError,
    MarketDataProvider,
    MarketDataRequest,
)


CacheFormat = Literal["csv", "parquet"]
_CACHE_SCHEMA_VERSION = 1


def _required_datasets(request: MarketDataRequest) -> set[str]:
    names = {"prices", "adjusted_prices", "volume", "corporate_actions"}
    if request.benchmark:
        names.update(("benchmark_prices", "benchmark_adjusted_prices"))
    return names


class CacheError(MarketDataError):
    """Raised when a cache entry cannot be read or written safely."""


class MarketDataCache:
    """Persist provider results with a checksummed JSON manifest."""

    def __init__(
        self,
        root: str | Path,
        *,
        file_format: CacheFormat = "csv",
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if file_format not in {"csv", "parquet"}:
            raise ValueError("file_format must be 'csv' or 'parquet'")
        self.root = Path(root)
        self.file_format = file_format
        self._clock = clock or (lambda: datetime.now(UTC))

    def get_or_fetch(
        self,
        provider: MarketDataProvider,
        request: MarketDataRequest,
        *,
        refresh: bool = False,
    ) -> MarketDataBundle:
        """Return a valid cache hit or retrieve and persist fresh provider data."""

        source = getattr(provider, "cache_source", None)
        if not refresh:
            try:
                return self.load(provider.name, request, source=source)
            except CacheError:
                pass
        bundle = provider.fetch(request)
        if source != getattr(provider, "cache_source", None):
            raise CacheError("source dataset changed during retrieval")
        self.store(provider.name, request, bundle, source=source)
        return bundle

    def validate(
        self, provider_name: str, request: MarketDataRequest, *, source: dict[str, str] | None = None
    ) -> tuple[bool, str]:
        """Check manifest identity, file presence, and SHA-256 checksums."""

        entry = self._entry_path(provider_name, request, source)
        manifest_path = entry / "manifest.json"
        if not manifest_path.is_file():
            return False, "manifest does not exist"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            return False, f"manifest is unreadable: {exc}"
        if not isinstance(manifest, dict):
            return False, "manifest must be an object"
        if manifest.get("source") != source:
            return False, "source dataset does not match"
        if manifest.get("schema_version") != _CACHE_SCHEMA_VERSION:
            return False, "unsupported cache schema version"
        if manifest.get("provider") != provider_name:
            return False, "provider does not match"
        if manifest.get("request") != _request_mapping(request):
            return False, "request does not match"
        if manifest.get("file_format") != self.file_format:
            return False, "cache file format does not match"
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            return False, "manifest has no dataset files"
        required = _required_datasets(request)
        if missing := required.difference(files):
            return False, "missing required datasets: " + ", ".join(sorted(missing))
        if set(files) != required:
            return False, "unexpected dataset in manifest"
        for name, details in files.items():
            if not isinstance(details, dict) or details.get("name") != f"{name}.{self.file_format}":
                return False, "manifest contains invalid file metadata"
            path = entry / details["name"]
            if not path.is_file():
                return False, f"cached file does not exist: {path.name}"
            if _sha256(path) != details.get("sha256"):
                return False, f"checksum mismatch: {path.name}"
        return True, "valid"

    def store(
        self,
        provider_name: str,
        request: MarketDataRequest,
        bundle: MarketDataBundle,
        *,
        source: dict[str, str] | None = None,
    ) -> Path:
        """Write a bundle and manifest, returning the cache entry directory."""

        entry = self._entry_path(provider_name, request, source)
        datasets = _bundle_datasets(bundle)
        if set(datasets) != _required_datasets(request):
            raise CacheError("bundle datasets do not match the requested benchmark")
        entry.mkdir(parents=True, exist_ok=True)
        files: dict[str, dict[str, Any]] = {}
        for dataset_name, frame in datasets.items():
            filename = f"{dataset_name}.{_extension(self.file_format)}"
            path = entry / filename
            _write_frame(frame, path, self.file_format)
            files[dataset_name] = {
                "name": filename,
                "sha256": _sha256(path),
                "rows": len(frame),
                "columns": [str(column) for column in frame.columns],
            }
        created_at = self._clock()
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=UTC)
        manifest = {
            "schema_version": _CACHE_SCHEMA_VERSION,
            "created_at": created_at.astimezone(UTC).isoformat(),
            "provider": provider_name,
            "source": source,
            "request": _request_mapping(request),
            "file_format": self.file_format,
            "provider_metadata": bundle.metadata,
            "files": files,
        }
        (entry / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        return entry

    def load(
        self, provider_name: str, request: MarketDataRequest, *, source: dict[str, str] | None = None
    ) -> MarketDataBundle:
        """Load a bundle only after successful cache validation."""

        valid, reason = self.validate(provider_name, request, source=source)
        if not valid:
            raise CacheError(f"invalid cache entry: {reason}")
        entry = self._entry_path(provider_name, request, source)
        manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
        loaded = {
            name: _read_frame(entry / details["name"], self.file_format)
            for name, details in manifest["files"].items()
        }
        return MarketDataBundle(
            prices=loaded["prices"],
            adjusted_prices=loaded["adjusted_prices"],
            volume=loaded["volume"],
            benchmark_prices=_frame_to_optional_series(loaded.get("benchmark_prices")),
            benchmark_adjusted_prices=_frame_to_optional_series(
                loaded.get("benchmark_adjusted_prices")
            ),
            corporate_actions=loaded["corporate_actions"],
            metadata=manifest.get("provider_metadata", {}),
        )

    def manifest_path(
        self, provider_name: str, request: MarketDataRequest, *, source: dict[str, str] | None = None
    ) -> Path:
        """Locate the manifest. For a local dataset, pass source=provider.cache_source."""

        return self._entry_path(provider_name, request, source) / "manifest.json"

    def _entry_path(
        self, provider_name: str, request: MarketDataRequest, source: dict[str, str] | None
    ) -> Path:
        if provider_name == "local" and not source:
            raise CacheError("local cache entries require a source identity")
        identity = json.dumps(
            {
                "provider": provider_name,
                "request": _request_mapping(request),
                "source": source,
                "format": self.file_format,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        key = hashlib.sha256(identity).hexdigest()[:20]
        safe_provider = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in provider_name
        )
        return self.root / safe_provider / key


def _request_mapping(request: MarketDataRequest) -> dict[str, Any]:
    return {
        "tickers": list(request.tickers),
        "start_date": request.start_date.isoformat(),
        "end_date": request.end_date.isoformat(),
        "benchmark": request.benchmark,
        "currency": request.currency,
    }


def _bundle_datasets(bundle: MarketDataBundle) -> dict[str, pd.DataFrame]:
    datasets = {
        "prices": bundle.prices,
        "adjusted_prices": bundle.adjusted_prices,
        "volume": bundle.volume,
        "corporate_actions": bundle.corporate_actions,
    }
    if bundle.benchmark_prices is not None:
        datasets["benchmark_prices"] = bundle.benchmark_prices.to_frame(name="value")
    if bundle.benchmark_adjusted_prices is not None:
        datasets["benchmark_adjusted_prices"] = bundle.benchmark_adjusted_prices.to_frame(
            name="value"
        )
    return datasets


def _write_frame(frame: pd.DataFrame, path: Path, file_format: CacheFormat) -> None:
    try:
        if file_format == "csv":
            frame.to_csv(path, index=True, index_label="__index__")
        else:
            frame.to_parquet(path, index=True)
    except (OSError, ImportError, ValueError) as exc:
        raise CacheError(f"failed to write cache file {path}: {exc}") from exc


def _read_frame(path: Path, file_format: CacheFormat) -> pd.DataFrame:
    try:
        if file_format == "csv":
            frame = pd.read_csv(path, index_col="__index__", parse_dates=True)
            frame.index.name = None
            return frame
        return pd.read_parquet(path)
    except (OSError, ImportError, ValueError) as exc:
        raise CacheError(f"failed to read cache file {path}: {exc}") from exc


def _frame_to_optional_series(frame: pd.DataFrame | None) -> pd.Series | None:
    if frame is None:
        return None
    if frame.shape[1] != 1:
        raise CacheError("cached benchmark dataset must have exactly one column")
    return frame.iloc[:, 0].rename(None)


def _extension(file_format: CacheFormat) -> str:
    return "csv" if file_format == "csv" else "parquet"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
