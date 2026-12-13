"""Regression checks that the FYERS Weinstein screener uses only the authoritative 450-stock master."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fyers_master import load_fyers_master
from fyers_relative_strength_weinstein import _fyers_universe


def main():
    master = load_fyers_master()
    universe = _fyers_universe()

    expected = {}
    for row in master.itertuples(index=False):
        for raw in row.Stock_Tickers.split(","):
            symbol = raw.strip().upper().removesuffix(".NS")
            if symbol:
                expected[symbol] = (row.Official_Sector, row.Microsector)

    actual = {
        str(row.Symbol).upper(): (str(row.Sector), str(row.Microsector))
        for row in universe.itertuples(index=False)
    }

    assert len(master) == 93
    assert master["Official_Sector"].nunique() == 12
    assert len(universe) == 450
    assert universe["Symbol"].nunique() == 450
    assert actual == expected, "Screener universe/classification differs from the authoritative FYERS master."
    assert set(universe["Ticker"]) == {f"{symbol}.NS" for symbol in expected}

    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "AUTO_UNIVERSE" not in app_source
    assert "nse500_screener" not in app_source
    assert "fyers_relative_strength_weinstein" in app_source
    assert not (ROOT / "nse500_screener.py").exists()

    ivi_source = (ROOT / "institutional_volume_intelligence.py").read_text(encoding="utf-8")
    volume_data_source = (ROOT / "institutional_volume_data.py").read_text(encoding="utf-8")
    assert "load_nse_futures_master" not in ivi_source
    assert "FYERS_FO_MASTER_URL" not in volume_data_source
    assert "symbols = sorted(memberships)" in ivi_source

    print("FYERS WEINSTEIN UNIVERSE REGRESSION: PASS")
    print("450 unique stocks · 12 official sectors · 93 microsectors")
    print("Screener memberships exactly match the authoritative master CSV.")


if __name__ == "__main__":
    main()
