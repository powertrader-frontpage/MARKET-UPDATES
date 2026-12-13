"""Runtime validation for the authoritative FYERS 12-sector / 93-microsector master."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fyers_master import build_fyers_classification, load_fyers_master


def main():
    frame = load_fyers_master()
    master, ticker_sector, ticker_microsector, micro_baskets, sector_baskets = build_fyers_classification()
    assert len(frame) == 93
    assert frame["Official_Sector"].nunique() == 12
    assert len(ticker_sector) == len(ticker_microsector) == 448
    assert len(micro_baskets) == 93
    assert len(sector_baskets) == 12
    assert sum(len(items) for items in micro_baskets.values()) == 448
    assert sum(len(items) for items in sector_baskets.values()) == 448
    assert set(ticker_sector) == set(ticker_microsector)
    assert all(symbol.endswith(".NS") for basket in micro_baskets.values() for symbol in basket)
    print("FYERS MASTER RUNTIME: PASS")
    print(f"Official sectors: {len(sector_baskets)}")
    print(f"Microsectors: {len(micro_baskets)}")
    print(f"Unique stock assignments: {len(ticker_sector)}")
    print("All ticker-to-sector and ticker-to-microsector mappings are unique and consistent.")


if __name__ == "__main__":
    main()
