"""Single source of truth for FYERS Phase 1 stock classification.

The final 12-sector / 93-microsector CSV is authoritative. Dashboard parent
groups are descriptive only and must never be used to infer Official_Sector.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parent
MASTER_PATH = ROOT / "data" / "fyers_12_sector_93_microsectors_master_450.csv"
REQUIRED_COLUMNS = [
    "Official_Sector", "Microsector", "Dashboard_Parent_Group",
    "Stock_Count", "Stock_Tickers",
]
EXPECTED_SECTOR_COUNT = 12
EXPECTED_MICROSECTOR_COUNT = 93


def load_fyers_master(path: str | Path = MASTER_PATH) -> pd.DataFrame:
    """Load and strictly validate the final FYERS master without altering labels."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Final FYERS 93-microsector master not found: {csv_path}")
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("FYERS master is missing required columns: " + ", ".join(missing))
    frame = frame[REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        frame[column] = frame[column].astype(str).str.strip()
    for column in ("Official_Sector", "Microsector", "Dashboard_Parent_Group", "Stock_Tickers"):
        if frame[column].eq("").any():
            raise ValueError(f"FYERS master contains blank values in {column}.")
    if frame["Microsector"].duplicated().any():
        duplicates = sorted(frame.loc[frame["Microsector"].duplicated(False), "Microsector"].unique())
        raise ValueError("Duplicate FYERS microsector names: " + ", ".join(duplicates))
    sectors = set(frame["Official_Sector"])
    if len(sectors) != EXPECTED_SECTOR_COUNT:
        raise ValueError(f"Expected {EXPECTED_SECTOR_COUNT} official sectors; found {len(sectors)}.")
    if len(frame) != EXPECTED_MICROSECTOR_COUNT:
        raise ValueError(f"Expected {EXPECTED_MICROSECTOR_COUNT} microsectors; found {len(frame)}.")
    frame["Stock_Count"] = pd.to_numeric(frame["Stock_Count"], errors="raise").astype(int)
    memberships: Dict[str, Tuple[str, str]] = {}
    for row in frame.itertuples(index=False):
        tickers = [ticker.strip().upper() for ticker in row.Stock_Tickers.split(",") if ticker.strip()]
        if len(tickers) != row.Stock_Count:
            raise ValueError(
                f"{row.Microsector}: Stock_Count={row.Stock_Count}, but {len(tickers)} tickers are listed."
            )
        if len(tickers) != len(set(tickers)):
            raise ValueError(f"{row.Microsector} contains duplicate ticker entries.")
        for ticker in tickers:
            previous = memberships.get(ticker)
            current = (row.Official_Sector, row.Microsector)
            if previous and previous != current:
                raise ValueError(f"{ticker} has conflicting FYERS memberships: {previous} and {current}.")
            memberships[ticker] = current
    if len(memberships) != 450:
        raise ValueError(f"Expected 450 unique FYERS stock assignments; found {len(memberships)}.")
    frame.attrs["ticker_count"] = len(memberships)
    return frame


def build_fyers_classification(path: str | Path = MASTER_PATH, suffix: str = ".NS"):
    """Return validated master, ticker->sector, ticker->microsector and baskets."""
    frame = load_fyers_master(path)
    ticker_to_sector: Dict[str, str] = {}
    ticker_to_microsector: Dict[str, str] = {}
    microsector_baskets: Dict[str, List[str]] = {}
    sector_baskets: Dict[str, List[str]] = {}
    for row in frame.itertuples(index=False):
        tickers = sorted({item.strip().upper().removesuffix(".NS") + suffix
                          for item in row.Stock_Tickers.split(",") if item.strip()})
        microsector_baskets[row.Microsector] = tickers
        sector_baskets.setdefault(row.Official_Sector, [])
        sector_baskets[row.Official_Sector].extend(tickers)
        for ticker in tickers:
            ticker_key = ticker.removesuffix(suffix)
            ticker_to_sector[ticker_key] = row.Official_Sector
            ticker_to_microsector[ticker_key] = row.Microsector
    sector_baskets = {key: sorted(set(value)) for key, value in sector_baskets.items()}
    return frame, ticker_to_sector, ticker_to_microsector, microsector_baskets, sector_baskets


def get_fyers_micro_sectors(path: str | Path = MASTER_PATH, suffix: str = ".NS"):
    """Compatibility shape for FYERS Phase 1: microsector -> (official sector, tickers)."""
    frame = load_fyers_master(path)
    return {
        row.Microsector: (
            row.Official_Sector,
            sorted({item.strip().upper().removesuffix(".NS") + suffix
                    for item in row.Stock_Tickers.split(",") if item.strip()}),
        )
        for row in frame.itertuples(index=False)
    }
