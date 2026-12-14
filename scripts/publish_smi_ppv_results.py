"""Publish the canonical full-universe SMI + PPV results for downstream read-only clients."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yfinance as yf

from smi_ppv_engine import evaluate_latest_setup
from smi_ppv_screener import _bars, build_rotation_zones, completed_daily_through, completed_weekly
MASTER_PATH = ROOT / "data" / "fyers_12_sector_93_microsectors_master_450.csv"
OUT = ROOT / "data" / "published_smi_ppv"
SECTOR_INDEX = {
    "IT": "^CNXIT", "Pharma": "^CNXPHARMA", "Auto": "^CNXAUTO",
    "Metal": "^CNXMETAL", "Energy": "^CNXENERGY", "FMCG": "^CNXFMCG",
    "Realty": "^CNXREALTY", "Financial Services": "NIFTY_FIN_SERVICE.NS",
    "PSU Bank": "^CNXPSUBANK", "Media": "^CNXMEDIA",
    "Infrastructure": "^CNXINFRA", "Consumption": "^CNXCONSUM",
}

def download_universe(symbols):
    frames = {}
    symbols = sorted(set(symbols))
    for start in range(0, len(symbols), 60):
        batch = symbols[start:start+60]
        raw = yf.download(batch, period="2y", interval="1d", group_by="ticker",
                          auto_adjust=True, progress=False, threads=True, timeout=30)
        if raw is None or raw.empty:
            continue
        for ticker in batch:
            frame = _bars(raw, ticker)
            if not frame.empty:
                frames[ticker] = frame
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index()

def main():
    master = pd.read_csv(MASTER_PATH)
    tickers = sorted({s.strip().upper().removesuffix(".NS") + ".NS"
                      for cell in master["Stock_Tickers"] for s in str(cell).split(",") if s.strip()})
    if len(tickers) != 450:
        raise RuntimeError(f"Expected 450 master tickers, found {len(tickers)}")
    universe = tickers + list(SECTOR_INDEX.values()) + ["^NSEI"]
    raw = download_universe(universe)
    if raw.empty or _bars(raw, "^NSEI").empty:
        raise RuntimeError("NIFTY 50 / market history unavailable; refusing to publish empty results")
    OUT.mkdir(parents=True, exist_ok=True)
    generated = datetime.now(timezone.utc).isoformat()
    for timeframe in ("Daily", "Weekly"):
        sector_zones, micro_zones = build_rotation_zones(raw, master, timeframe)
        rows = []
        for row in master.itertuples(index=False):
            sz, mz = sector_zones.get(row.Official_Sector), micro_zones.get(row.Microsector)
            if not sz or not mz:
                continue
            for ticker in [s.strip().upper().removesuffix(".NS") + ".NS"
                           for s in str(row.Stock_Tickers).split(",") if s.strip()]:
                bars = _bars(raw, ticker)
                if bars.empty:
                    continue
                bars.index = pd.to_datetime(bars.index)
                if bars.index.tz is not None:
                    bars.index = bars.index.tz_localize(None)
                bars = (completed_weekly(bars) if timeframe == "Weekly"
                        else bars[bars.index.date <= completed_daily_through()])
                signal = evaluate_latest_setup(bars, sz, mz)
                if signal:
                    rows.append({"Timeframe": timeframe, "Stock": ticker.removesuffix(".NS"),
                                 "Sector": row.Official_Sector, "Sector zone": sz,
                                 "Microsector": row.Microsector, "Microsector zone": mz, **signal})
        result = pd.DataFrame(rows)
        payload = {"generated_at_utc": generated, "timeframe": timeframe,
                   "universe_count": len(tickers), "signal_count": len(result),
                   "signals": result.to_dict(orient="records")}
        target = OUT / f"{timeframe.lower()}.json"
        target.write_text(json.dumps(payload, default=str, separators=(",", ":")), encoding="utf-8")
        print(f"{timeframe}: published {len(result)} signals from {len(tickers)} stocks to {target}")
    (OUT / "manifest.json").write_text(json.dumps({
        "generated_at_utc": generated, "universe_count": len(tickers),
        "files": ["daily.json", "weekly.json"]
    }, separators=(",", ":")), encoding="utf-8")

if __name__ == "__main__":
    main()
