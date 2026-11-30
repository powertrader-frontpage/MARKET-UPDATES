"""Canonical F&O Sector/Microsector universe for Market Terminal.

The uploaded F&O master is the sole source of stock membership and
classification. Price, benchmark and scoring calculations remain in callers.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
ROTATION_PATH = ROOT / "data" / "fno_sector_microsector_master.csv"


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
    """Load and validate the one authoritative 221-stock F&O master."""
    if not ROTATION_PATH.is_file():
        raise FileNotFoundError(f"The canonical F&O master is missing: {ROTATION_PATH}")
    master = pd.read_csv(ROTATION_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"Symbol", "Company", "Sector", "Microsector"}
    missing = required.difference(master.columns)
    if missing:
        raise ValueError("F&O master is missing columns: " + ", ".join(sorted(missing)))
    for column in required:
        master[column] = master[column].astype(str).str.strip()
    master["Symbol"] = master["Symbol"].str.upper()
    duplicate_symbols = sorted(master.loc[master["Symbol"].duplicated(keep=False), "Symbol"].unique())
    if duplicate_symbols:
        raise ValueError("Duplicate NSE symbols in F&O master: " + ", ".join(duplicate_symbols))
    if len(master) != 221 or master["Symbol"].eq("").any():
        raise ValueError("F&O master must contain exactly 221 unique, nonblank NSE symbols.")
    for column in ("Company", "Sector", "Microsector"):
        if master[column].eq("").any():
            raise ValueError(f"F&O master contains blank {column} values.")
    conflicts = master.groupby("Microsector")["Sector"].nunique()
    conflicting = sorted(conflicts[conflicts.ne(1)].index.tolist())
    if conflicting:
        raise ValueError("A Microsector maps to multiple Sectors: " + ", ".join(conflicting))
    if master["Sector"].nunique() != 11 or master["Microsector"].nunique() != 54:
        raise ValueError("F&O master taxonomy changed: expected 11 sectors and 54 microsectors.")

    # Compatibility columns used by existing pages; they do not alter source labels.
    master["Assignment_Status"] = "Verified · uploaded F&O master"
    master["Industry"] = master["Microsector"]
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
        "draft_assignments": 0,
        "price_symbols_are_provisional": False,
    }
    return baskets, metadata, master


@lru_cache(maxsize=1)
def canonical_microsector_lookup():
    """Map each F&O NSE symbol and Yahoo ticker to its supplied Microsector."""
    _, _, master = load_canonical_microsectors()
    lookup = dict(zip(master["Symbol"], master["Microsector"]))
    lookup.update({symbol + ".NS": micro for symbol, micro in lookup.copy().items()})
    return lookup


@lru_cache(maxsize=1)
def canonical_sector_lookup():
    """Map each F&O NSE symbol and Yahoo ticker to its supplied Sector."""
    _, _, master = load_canonical_microsectors()
    lookup = dict(zip(master["Symbol"], master["Sector"]))
    lookup.update({symbol + ".NS": sector for symbol, sector in lookup.copy().items()})
    return lookup


@lru_cache(maxsize=1)
def canonical_classification_lookup():
    """Return the shared Sector and Microsector for every F&O stock."""
    _, _, master = load_canonical_microsectors()
    return {
        row.Symbol: {
            "Sector": row.Sector,
            "Microsector": row.Microsector,
            "Assignment_Status": row.Assignment_Status,
        }
        for row in master.itertuples(index=False)
    }


@lru_cache(maxsize=1)
def canonical_price_ticker_lookup():
    """Return direct NSE-to-Yahoo ticker mappings for the F&O universe."""
    _, _, master = load_canonical_microsectors()
    return dict(zip(master["Symbol"], master["Yahoo_Symbol"]))


def map_to_canonical_price_ticker(symbol: str) -> str:
    """Map a known F&O symbol to its Yahoo ticker; preserve benchmark tickers."""
    value = str(symbol).strip().upper()
    if not value:
        return value
    if value.startswith("^"):
        return value
    base = value[:-3] if value.endswith(".NS") else value
    return canonical_price_ticker_lookup().get(base, base + ".NS")
