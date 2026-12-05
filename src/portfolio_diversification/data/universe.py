"""Explicit, auditable definitions of Brazilian equity universes."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Iterable


class UniverseKind(StrEnum):
    """Supported categories of Brazilian equity universes."""

    IBOVESPA = "ibovespa"
    IBRX_100 = "ibrx_100"
    SMALL_CAP = "small_cap"
    BROAD = "broad"
    CUSTOM = "custom"


class MembershipBasis(StrEnum):
    """Provenance of the supplied constituent set.

    Current, point-in-time, and historical records represent individual snapshots.
    Historical snapshots come from archived compositions. A custom list carries no
    index membership claim.
    """

    CURRENT = "current"
    POINT_IN_TIME = "point_in_time"
    HISTORICAL = "historical"
    CUSTOM = "custom"


_SNAPSHOT_BASES = {
    MembershipBasis.CURRENT,
    MembershipBasis.POINT_IN_TIME,
    MembershipBasis.HISTORICAL,
}


def _optional_date(value: str | date | None, field_name: str) -> date | None:
    if value in (None, ""):
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field_name} must use YYYY-MM-DD format") from exc


@dataclass(frozen=True, slots=True)
class Security:
    """A listed share class associated with a corporate issuer."""

    ticker: str
    issuer_id: str
    company_name: str
    sector: str = "Unknown"
    subsector: str = "Unknown"
    share_class: str = "Unknown"
    listing_date: date | None = None
    delisting_date: date | None = None

    def __post_init__(self) -> None:
        ticker = self.ticker.strip().upper()
        issuer_id = self.issuer_id.strip()
        company_name = self.company_name.strip()
        if not ticker:
            raise ValueError("ticker cannot be empty")
        if not issuer_id:
            raise ValueError("issuer_id cannot be empty")
        if not company_name:
            raise ValueError("company_name cannot be empty")
        if self.listing_date and self.delisting_date and self.listing_date > self.delisting_date:
            raise ValueError("listing_date cannot be later than delisting_date")
        object.__setattr__(self, "ticker", ticker)
        object.__setattr__(self, "issuer_id", issuer_id)
        object.__setattr__(self, "company_name", company_name)
        object.__setattr__(self, "sector", self.sector.strip() or "Unknown")
        object.__setattr__(self, "subsector", self.subsector.strip() or "Unknown")
        object.__setattr__(self, "share_class", self.share_class.strip() or "Unknown")

    def is_listed_on(self, when: date) -> bool:
        """Return whether this share class was listed on the supplied date."""

        return (self.listing_date is None or self.listing_date <= when) and (
            self.delisting_date is None or when <= self.delisting_date
        )


@dataclass(frozen=True, slots=True)
class Universe:
    """A constituent set with explicit temporal provenance."""

    name: str
    kind: UniverseKind
    membership_basis: MembershipBasis
    securities: tuple[Security, ...]
    source: str
    as_of: date | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("universe name cannot be empty")
        if not self.source.strip():
            raise ValueError("universe source cannot be empty")
        if not self.securities:
            raise ValueError("universe must contain at least one security")
        tickers = [security.ticker for security in self.securities]
        duplicates = sorted({ticker for ticker in tickers if tickers.count(ticker) > 1})
        if duplicates:
            raise ValueError(f"duplicate tickers in universe: {', '.join(duplicates)}")
        if self.membership_basis in _SNAPSHOT_BASES and self.as_of is None:
            raise ValueError("membership snapshots require an as_of date")

    def eligible(
        self,
        when: date | None = None,
        *,
        issuer_level: bool = False,
    ) -> tuple[Security, ...]:
        """Return eligible constituents at the snapshot date, or filter a custom list.

        For index membership at another date, use a constituent snapshot for that date.
        To study a fixed cohort across dates, call :meth:`listed_members` explicitly.
        """

        if self.membership_basis in _SNAPSHOT_BASES and when is not None and when != self.as_of:
            raise ValueError(
                f"membership is only available for the snapshot date {self.as_of}; "
                "use a matching snapshot or listed_members() for a fixed-cohort analysis"
            )
        return self.listed_members(when, issuer_level=issuer_level)

    def listed_members(
        self,
        when: date | None = None,
        *,
        issuer_level: bool = False,
    ) -> tuple[Security, ...]:
        """Filter the supplied fixed set by known listing and delisting dates.

        This method makes no index membership claim about the date being queried.
        Missing listing dates are treated as open bounds. Issuer-level selection
        keeps the lexicographically first eligible ticker per issuer. Pre-filter
        the source data if a liquidity-based share-class rule is required.
        """

        effective_date = when or self.as_of
        selected = (
            self.securities
            if effective_date is None
            else tuple(
                security
                for security in self.securities
                if security.is_listed_on(effective_date)
            )
        )
        selected = tuple(sorted(selected, key=lambda security: security.ticker))
        if not issuer_level:
            return selected

        by_issuer: dict[str, Security] = {}
        for security in selected:
            by_issuer.setdefault(security.issuer_id, security)
        return tuple(sorted(by_issuer.values(), key=lambda security: security.ticker))

    @property
    def issuer_count(self) -> int:
        """Return the number of distinct corporate issuers."""

        return len({security.issuer_id for security in self.securities})


_REQUIRED_CSV_FIELDS = {"ticker", "issuer_id", "company_name"}


def load_universe_csv(
    path: str | Path,
    *,
    name: str,
    kind: UniverseKind,
    membership_basis: MembershipBasis,
    source: str,
    as_of: date | None = None,
    notes: str = "",
) -> Universe:
    """Load a universe from a CSV file without inferring historical membership."""

    csv_path = Path(path)
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        missing = sorted(_REQUIRED_CSV_FIELDS - fieldnames)
        if missing:
            raise ValueError(f"missing universe CSV columns: {', '.join(missing)}")
        securities = tuple(_security_from_row(row) for row in reader)
    return Universe(
        name=name,
        kind=kind,
        membership_basis=membership_basis,
        securities=securities,
        source=source,
        as_of=as_of,
        notes=notes,
    )


def _security_from_row(row: dict[str, str | None]) -> Security:
    def value(field_name: str, default: str = "") -> str:
        return row.get(field_name) or default

    return Security(
        ticker=value("ticker"),
        issuer_id=value("issuer_id"),
        company_name=value("company_name"),
        sector=value("sector", "Unknown"),
        subsector=value("subsector", "Unknown"),
        share_class=value("share_class", "Unknown"),
        listing_date=_optional_date(value("listing_date"), "listing_date"),
        delisting_date=_optional_date(value("delisting_date"), "delisting_date"),
    )


def validate_supported_kind(value: str) -> UniverseKind:
    """Parse a configured universe kind with an informative error."""

    try:
        return UniverseKind(value)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in UniverseKind)
        raise ValueError(
            f"unsupported universe kind {value!r}; expected one of: {allowed}"
        ) from exc


def issuers(securities: Iterable[Security]) -> set[str]:
    """Return distinct issuer identifiers from a security collection."""

    return {security.issuer_id for security in securities}
