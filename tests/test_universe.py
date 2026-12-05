"""Tests for explicit equity-universe management."""

from datetime import date

import pytest

from portfolio_diversification.data.universe import (
    MembershipBasis,
    Security,
    Universe,
    UniverseKind,
    load_universe_csv,
)


def security(ticker: str, issuer: str, **dates: date) -> Security:
    return Security(
        ticker=ticker,
        issuer_id=issuer,
        company_name=f"Company {issuer}",
        listing_date=dates.get("listing_date"),
        delisting_date=dates.get("delisting_date"),
    )


def test_security_normalizes_identifiers_and_checks_listing_dates() -> None:
    item = Security(" petr4 ", "issuer-1", " Petrobras ", sector="")

    assert item.ticker == "PETR4"
    assert item.company_name == "Petrobras"
    assert item.sector == "Unknown"

    with pytest.raises(ValueError, match="listing_date cannot be later"):
        security(
            "OLD3",
            "old",
            listing_date=date(2021, 1, 1),
            delisting_date=date(2020, 1, 1),
        )


@pytest.mark.parametrize(
    "membership_basis",
    [MembershipBasis.CURRENT, MembershipBasis.POINT_IN_TIME, MembershipBasis.HISTORICAL],
)
def test_membership_snapshot_requires_as_of_date(membership_basis: MembershipBasis) -> None:
    with pytest.raises(ValueError, match="require an as_of date"):
        Universe(
            name="Current index",
            kind=UniverseKind.IBOVESPA,
            membership_basis=membership_basis,
            securities=(security("AAA3", "a"),),
            source="provider",
        )


def test_eligibility_and_issuer_level_selection() -> None:
    universe = Universe(
        name="Point-in-time example",
        kind=UniverseKind.CUSTOM,
        membership_basis=MembershipBasis.POINT_IN_TIME,
        securities=(
            security("BBBB4", "issuer-b"),
            security("BBBB3", "issuer-b"),
            security("AAAA3", "issuer-a", delisting_date=date(2020, 12, 31)),
        ),
        source="test fixture",
        as_of=date(2021, 1, 1),
    )

    assert [item.ticker for item in universe.eligible()] == ["BBBB3", "BBBB4"]
    assert [item.ticker for item in universe.eligible(issuer_level=True)] == ["BBBB3"]
    assert universe.issuer_count == 2


@pytest.mark.parametrize(
    "membership_basis",
    [MembershipBasis.CURRENT, MembershipBasis.POINT_IN_TIME, MembershipBasis.HISTORICAL],
)
def test_snapshot_membership_cannot_be_queried_on_other_dates(
    membership_basis: MembershipBasis,
) -> None:
    universe = Universe(
        name="Index snapshot",
        kind=UniverseKind.IBOVESPA,
        membership_basis=membership_basis,
        securities=(security("AAAA3", "a", listing_date=date(2010, 1, 1)),),
        source="test fixture",
        as_of=date(2025, 1, 1),
    )

    for other_date in (date(2015, 1, 1), date(2026, 1, 1)):
        with pytest.raises(ValueError, match="membership is only available.*2025-01-01"):
            universe.eligible(other_date)

    assert universe.eligible(date(2025, 1, 1)) == universe.securities
    assert universe.listed_members(date(2015, 1, 1)) == universe.securities
    assert universe.listed_members(date(2009, 1, 1)) == ()


def test_custom_list_can_be_filtered_by_listing_date() -> None:
    universe = Universe(
        name="Custom list",
        kind=UniverseKind.CUSTOM,
        membership_basis=MembershipBasis.CUSTOM,
        securities=(security("AAAA3", "a", listing_date=date(2010, 1, 1)),),
        source="test fixture",
    )

    assert universe.eligible(date(2009, 1, 1)) == ()
    assert universe.eligible(date(2015, 1, 1)) == universe.securities


def test_duplicate_tickers_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate tickers.*AAAA3"):
        Universe(
            name="Duplicates",
            kind=UniverseKind.CUSTOM,
            membership_basis=MembershipBasis.CUSTOM,
            securities=(security("AAAA3", "a"), security("aaaa3", "a")),
            source="test fixture",
        )


def test_load_universe_csv_preserves_provenance(tmp_path) -> None:
    path = tmp_path / "universe.csv"
    path.write_text(
        "ticker,issuer_id,company_name,sector,subsector,share_class,listing_date,delisting_date\n"
        "PETR4,petrobras,Petrobras,Oil and Gas,Exploration,PN,2000-01-01,\n",
        encoding="utf-8",
    )

    universe = load_universe_csv(
        path,
        name="Research sample",
        kind=UniverseKind.CUSTOM,
        membership_basis=MembershipBasis.CUSTOM,
        source="researcher-supplied fixture",
    )

    assert universe.securities[0].listing_date == date(2000, 1, 1)
    assert universe.source == "researcher-supplied fixture"
