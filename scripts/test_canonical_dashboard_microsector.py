"""Validation for the final 500-stock, 20-sector, 63-microsector master."""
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

    assert len(master) == 500, metadata
    assert master["Symbol"].nunique() == 500
    assert master["Sector"].nunique() == 20
    assert master["Microsector"].nunique() == 63
    assert len(baskets) == 63
    assert not master[["Symbol", "Company", "Sector", "Microsector"]].eq("").any().any()
    assert not master["Symbol"].duplicated().any()
    assert master.groupby("Microsector")["Sector"].nunique().eq(1).all()
    assert sum(len(tickers) for _, tickers in baskets.values()) == 500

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
    print("PASS: 500 stocks, 20 sectors, 63 microsectors; single-source symbol and parent consistency verified.")
    print("Assignment statuses:", metadata["assignment_status_counts"])


if __name__ == "__main__":
    main()
