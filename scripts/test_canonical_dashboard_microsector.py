"""Validation for the uploaded 221-stock F&O, 11-sector, 54-microsector master."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from canonical_microsector import (
    load_canonical_microsectors,
    canonical_microsector_lookup,
    canonical_sector_lookup,
    canonical_classification_lookup,
    map_to_canonical_price_ticker,
)


def main():
    baskets, metadata, master = load_canonical_microsectors()
    micro_lookup = canonical_microsector_lookup()
    sector_lookup = canonical_sector_lookup()
    classification_lookup = canonical_classification_lookup()

    assert len(master) == 221, metadata
    assert master["Symbol"].nunique() == 221
    assert master["Sector"].nunique() == 11
    assert master["Microsector"].nunique() == 54
    assert len(baskets) == 54
    assert not master[["Symbol", "Company", "Sector", "Microsector"]].eq("").any().any()
    assert not master["Symbol"].duplicated().any()
    assert master.groupby("Microsector")["Sector"].nunique().eq(1).all()
    assert sum(len(tickers) for _, tickers in baskets.values()) == 221

    # Every stock resolves to exactly the same canonical classification.
    for row in master.itertuples(index=False):
        assert micro_lookup[row.Symbol] == row.Microsector
        assert sector_lookup[row.Symbol] == row.Sector
        assert classification_lookup[row.Symbol]["Microsector"] == row.Microsector
        assert classification_lookup[row.Symbol]["Sector"] == row.Sector
        assert micro_lookup[row.Symbol + ".NS"] == row.Microsector
        assert sector_lookup[row.Symbol + ".NS"] == row.Sector

    assert map_to_canonical_price_ticker("TCS") == "TCS.NS"
    assert map_to_canonical_price_ticker("TCS.NS") == "TCS.NS"
    print("PASS: 221 F&O stocks, 11 sectors, 54 microsectors; single-source symbol and parent consistency verified.")
    print("Assignment statuses:", metadata["assignment_status_counts"])


if __name__ == "__main__":
    main()
