"""Compatibility adapter over the one canonical F&O master.

All stock membership and Sector/Microsector labels come from
canonical_microsector.load_canonical_microsectors. No legacy classification
master or alias crosswalk is read here.
"""
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from canonical_microsector import load_canonical_microsectors

ROOT = Path(__file__).resolve().parent
MASTER_PATH = ROOT / "data" / "fno_sector_microsector_master.csv"


def load_canonical_runtime(
    master_path: str | Path = MASTER_PATH,
    alias_path: str | Path | None = None,
    suffix: str = ".NS",
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, List[str]], dict]:
    """Return the F&O master, symbol map, microsector baskets and audit.

    The optional legacy parameters remain accepted for call compatibility but
    are intentionally ignored: there is no alias layer in the new taxonomy.
    """
    if Path(master_path).resolve() != MASTER_PATH.resolve():
        raise ValueError("Canonical runtime only accepts the uploaded F&O master.")
    baskets, metadata, master = load_canonical_microsectors()
    canonical = master.copy()
    canonical["Canonical_Microsector"] = canonical["Microsector"]
    mapping = dict(zip(canonical["Symbol"], canonical["Canonical_Microsector"]))
    ticker_baskets = {
        name: [ticker.replace(".NS", suffix) if suffix != ".NS" else ticker for ticker in members]
        for name, (_parent, members) in baskets.items()
    }
    basket_symbols = [ticker.removesuffix(suffix) for members in ticker_baskets.values() for ticker in members]
    if len(mapping) != len(canonical) or len(basket_symbols) != len(set(basket_symbols)):
        raise ValueError("F&O canonical membership is not one-to-one.")
    if set(basket_symbols) != set(mapping):
        raise ValueError("Canonical baskets do not exactly match the F&O master symbols.")
    audit = {
        "master_rows": int(len(master)),
        "verified_rows": int(len(canonical)),
        "sectors": int(metadata["sectors"]),
        "canonical_microsectors": int(metadata["canonical_microsectors"]),
        "primary_memberships": int(len(basket_symbols)),
        "duplicate_primary_memberships": 0,
        "legacy_aliases_used": 0,
        "source": "data/fno_sector_microsector_master.csv",
    }
    return canonical, mapping, ticker_baskets, audit
