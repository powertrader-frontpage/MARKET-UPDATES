"""Canonical 500-stock Sector/Microsector rotation universe for Market Terminal.

The Nifty 500 mapping is the sole source for rotation grouping. The detailed
stock-classification master is joined only for descriptive stock metadata.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
ROTATION_PATH = ROOT / "data" / "nse500_sector_microsector_master.csv"

def rotation_zone_from_relative_strength(rel1: float, rel3: float) -> str:
    """Apply the dashboard's existing four-quadrant relative-strength thresholds."""
    if pd.isna(rel1) or pd.isna(rel3):
        return "Unclassified"
    return (
        "Leading" if rel3 >= 0 and rel1 >= 0 else
        "Weakening" if rel3 >= 0 else
        "Improving" if rel1 >= 0 else
        "Lagging"
    )


def relative_rotation_zone(aligned: pd.DataFrame, position: int | None = None) -> str | None:
    """Classify a stock against its benchmark using the existing 1M/3M rules."""
    if aligned is None or aligned.empty:
        return None
    current = aligned if position is None else aligned.iloc[:position + 1]
    if len(current) < 22:
        return None
    rel1 = (
        (current["stock"].iloc[-1] / current["stock"].iloc[-22] - 1) * 100
        - (current["bench"].iloc[-1] / current["bench"].iloc[-22] - 1) * 100
    )
    rel3 = (
        (current["stock"].iloc[-1] / current["stock"].iloc[-min(64, len(current))] - 1) * 100
        - (current["bench"].iloc[-1] / current["bench"].iloc[-min(64, len(current))] - 1) * 100
    )
    return rotation_zone_from_relative_strength(rel1, rel3)


@lru_cache(maxsize=1)
def load_canonical_microsectors():
    """Load the single authoritative 500-stock Sector/Microsector master."""
    if not ROTATION_PATH.is_file():
        raise FileNotFoundError("The canonical Nifty 500 Sector/Microsector master is missing.")

    master = pd.read_csv(ROTATION_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"Symbol", "Company", "Sector", "Microsector", "Assignment_Status"}
    missing = required.difference(master.columns)
    if missing:
        raise ValueError("Canonical master is missing columns: " + ", ".join(sorted(missing)))

    for column in required:
        master[column] = master[column].astype(str).str.strip()
    master["Symbol"] = master["Symbol"].str.upper()
    duplicate_symbols = sorted(master.loc[master["Symbol"].duplicated(keep=False), "Symbol"].unique())
    if duplicate_symbols:
        raise ValueError("Duplicate NSE symbols in canonical master: " + ", ".join(duplicate_symbols))
    if len(master) != 500 or master["Symbol"].eq("").any():
        raise ValueError("Canonical master must contain exactly 500 unique, nonblank NSE symbols.")
    for column in ("Company", "Sector", "Microsector"):
        if master[column].eq("").any():
            raise ValueError(f"Canonical master contains blank {column} values.")

    conflicts = master.groupby("Microsector")["Sector"].nunique()
    conflicting = sorted(conflicts[conflicts.ne(1)].index.tolist())
    if conflicting:
        raise ValueError("A Microsector maps to multiple Sectors: " + ", ".join(conflicting))

    master["Yahoo_Symbol"] = master["Symbol"] + ".NS"
    master["Canonical_Microsector"] = master["Microsector"]
    master["Reference_Group"] = master["Sector"]

    baskets = {}
    for microsector, rows in master.groupby("Microsector", sort=True):
        parent = rows["Sector"].iloc[0]
        baskets[str(microsector)] = (str(parent), sorted(rows["Yahoo_Symbol"].tolist()))

    sizes = master.groupby("Microsector").size()
    metadata = {
        "master_stocks": int(len(master)),
        "eligible_price_stocks": int(len(master)),
        "sectors": int(master["Sector"].nunique()),
        "canonical_microsectors": int(master["Microsector"].nunique()),
        "microsectors_with_price_coverage": 0,
        "single_stock_microsectors": int((sizes == 1).sum()),
        "two_stock_microsectors": int((sizes == 2).sum()),
        "microsectors_with_3plus_stocks": int((sizes >= 3).sum()),
        "microsectors_without_price_coverage": 0,
        "assignment_status_counts": master["Assignment_Status"].value_counts().to_dict(),
        "draft_assignments": int(master["Assignment_Status"].str.casefold().eq("draft - verify").sum()),
        "price_symbols_are_provisional": True,
    }
    return baskets, metadata, master


@lru_cache(maxsize=1)
def canonical_microsector_lookup():
    """Map each Nifty 500 NSE symbol and its direct Yahoo ticker to one Microsector."""
    _, _, joined = load_canonical_microsectors()
    lookup = dict(zip(joined["Symbol"], joined["Microsector"]))
    lookup.update({symbol + ".NS": micro for symbol, micro in lookup.copy().items()})
    return lookup


@lru_cache(maxsize=1)
def canonical_sector_lookup():
    """Map each Nifty 500 NSE symbol and its direct Yahoo ticker to one Sector."""
    _, _, joined = load_canonical_microsectors()
    lookup = dict(zip(joined["Symbol"], joined["Sector"]))
    lookup.update({symbol + ".NS": sector for symbol, sector in lookup.copy().items()})
    return lookup


@lru_cache(maxsize=1)
def canonical_classification_lookup():
    """Return the shared Sector, Microsector and assignment status for each stock."""
    _, _, joined = load_canonical_microsectors()
    return {
        row.Symbol: {
            "Sector": row.Sector,
            "Microsector": row.Microsector,
            "Assignment_Status": row.Assignment_Status,
        }
        for row in joined.itertuples(index=False)
    }


@lru_cache(maxsize=1)
def canonical_price_ticker_lookup():
    """Return direct NSE-to-Yahoo symbol mappings for the 500-stock trial universe."""
    _, _, joined = load_canonical_microsectors()
    return dict(zip(joined["Symbol"], joined["Yahoo_Symbol"]))


def map_to_canonical_price_ticker(symbol: str) -> str:
    """Map a stock to its current trial-universe Yahoo ticker."""
    value = str(symbol).strip().upper()
    if not value:
        return value
    if value.startswith("^"):
        return value
    base = value[:-3] if value.endswith(".NS") else value
    return canonical_price_ticker_lookup().get(base, base + ".NS")
