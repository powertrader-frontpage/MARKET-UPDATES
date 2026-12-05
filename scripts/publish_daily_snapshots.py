from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from canonical_microsector import load_canonical_microsectors
from canonical_rotation_context import _build_rotation_maps
from momentum_intelligence import _fetch_live_daily, _fetch_live_weekly
from public_data_publisher import publish_dataset
from weakness_breakdown_radar import _build_price_matrix, _download_daily, _series

MASTER_CSV = ROOT / "data" / "fno_sector_microsector_master.csv"
IST = ZoneInfo("Asia/Kolkata")


def _publish_rotation(baskets, master):
    symbols = tuple(sorted({str(symbol).upper() for _name, (_parent, members) in baskets.items() for symbol in members}))
    signature = tuple(
        (str(name), str(parent), tuple(sorted(str(s).upper() for s in members)))
        for name, (parent, members) in sorted(baskets.items())
    )
    sectors, micros, strengths, error = _build_rotation_maps(signature, symbols, ())
    if error:
        raise RuntimeError(f"Canonical rotation calculation failed: {error}")
    sector_rows = [{"Sector": k, "Zone": v,
                    "Weekly relative strength (pp)": strengths.get(k)}
                   for k, v in sorted(sectors.items())]
    micro_rows = [{"Microsector": k, "Sector": baskets[k][0], "Zone": v,
                   "Weekly relative strength (pp)": strengths.get(f"__MICRO__{k}")}
                  for k, v in sorted(micros.items())]
    stock_rows = master[["Company", "Symbol", "Sector", "Microsector"]].copy()
    stock_rows["Sector zone"] = stock_rows["Sector"].map(sectors).fillna("Insufficient data")
    stock_rows["Microsector zone"] = stock_rows["Microsector"].map(micros).fillna("Insufficient data")
    meta = {"universe": "221 canonical F&O stocks", "stocks": len(master),
            "sectors": len(sectors), "microsectors": len(micros),
            "rotation_method": "Existing canonical relative-strength and momentum rules"}
    if len(sectors) != 11 or len(micros) != 54:
        raise RuntimeError("Rotation output failed 11-sector / 54-microsector validation.")
    outcomes = [
        publish_dataset("sector-rotation", pd.DataFrame(sector_rows), {**meta, "dataset_scope": "11 sectors"}, 0),
        publish_dataset("microsector-rotation", pd.DataFrame(micro_rows), {**meta, "dataset_scope": "54 microsectors"}, 0),
        publish_dataset("stock-rotation", stock_rows, {**meta, "dataset_scope": "221 F&O constituents"}, 0),
    ]
    return sectors, micros, outcomes


def _recent_signal_frame(frame, now):
    if frame is None or frame.empty:
        return pd.DataFrame()
    today = now.date()
    yesterday = today - timedelta(days=1)
    dates = pd.to_datetime(frame["Last signal date"], errors="coerce").dt.date
    view = frame.loc[dates.isin({today, yesterday})].copy()
    if "Qualified signal" in view:
        view = view[~view["Qualified signal"].astype(str).str.startswith("BLOCKED · ")].copy()
    return view


def _publish_momentum(master, sector_zones, micro_zones, now):
    daily, daily_valid, daily_errors = _fetch_live_daily(master, now, sector_zones, micro_zones)
    weekly, weekly_valid, weekly_errors = _fetch_live_weekly(master, now, sector_zones, micro_zones)
    daily_view = _recent_signal_frame(daily, now)
    weekly_view = _recent_signal_frame(weekly, now)
    common = {"universe": "221 canonical F&O stocks", "macd_settings": "15/27/11",
              "blocked_rows_excluded": True, "published_at": now.isoformat()}
    d = publish_dataset("momentum-daily", daily_view,
                        {**common, "timeframe": "Daily", "stocks_with_usable_data": daily_valid,
                         "data_warnings": daily_errors}, 0)
    w = publish_dataset("momentum-weekly", weekly_view,
                        {**common, "timeframe": "Weekly", "stocks_with_usable_data": weekly_valid,
                         "data_warnings": weekly_errors}, 0)
    return [d, w]


def _publish_fresh_breakdown(baskets, master, sector_zones, micro_zones):
    sector_members, micro_membership = {}, {}
    for micro, (parent, symbols) in baskets.items():
        sector_members.setdefault(parent, set()).update(symbols)
        for symbol in symbols:
            micro_membership.setdefault(symbol, []).append(micro)
    sector_membership = {}
    for sector, symbols in sector_members.items():
        for symbol in symbols:
            sector_membership.setdefault(symbol, []).append(sector)
    universe = sorted(sector_membership)
    if len(universe) != 221:
        raise RuntimeError("Fresh Breakdown universe validation failed; expected 221 symbols.")

    price_map, fyers_count, yahoo_count = _build_price_matrix(universe, None)
    benchmark_raw = _download_daily(("^CRSLDX",))
    benchmark = _series(benchmark_raw, "^CRSLDX", "Close")
    if len(benchmark) < 22:
        raise RuntimeError("NIFTY 500 benchmark history unavailable; Fresh Breakdown not published.")
    benchmark_return = (float(benchmark.iloc[-1]) / float(benchmark.iloc[-22]) - 1) * 100
    weak = {"Weakening", "Lagging"}
    rows = []
    for symbol in universe:
        frame = price_map.get(symbol, pd.DataFrame())
        if frame.empty or not all(c in frame.columns for c in ("High", "Low", "Close", "Volume")):
            continue
        clean = pd.DataFrame({c: pd.to_numeric(frame[c], errors="coerce")
                              for c in ("High", "Low", "Close", "Volume")}).dropna().sort_index()
        if len(clean) < 55:
            continue
        c, lo, vol = clean["Close"], clean["Low"], clean["Volume"]
        ema20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
        prior20 = lo.shift(1).rolling(20, min_periods=20).min()
        avg20 = vol.shift(1).rolling(20, min_periods=20).mean()
        if pd.isna(prior20.iloc[-1]) or pd.isna(avg20.iloc[-1]) or avg20.iloc[-1] <= 0:
            continue
        price, ema, low20 = float(c.iloc[-1]), float(ema20.iloc[-1]), float(prior20.iloc[-1])
        vol_ratio = float(vol.iloc[-1] / avg20.iloc[-1])
        relative = (price / float(c.iloc[-22]) - 1) * 100 - benchmark_return
        sectors = sector_membership.get(symbol, [])
        micros = micro_membership.get(symbol, [])
        sz = [str(sector_zones.get(x, "Insufficient data")) for x in sectors]
        mz = [str(micro_zones.get(x, "Insufficient data")) for x in micros]
        checks = (price < low20 and price < ema and vol_ratio > 1.2 and relative < 0
                  and bool(sz) and all(x in weak for x in sz)
                  and bool(mz) and all(x in weak for x in mz))
        if not checks:
            continue
        depth = (low20 - price) / low20 * 100 if low20 else 0.0
        score = max(0.0, depth) * 2.0 + max(0.0, -relative) * 1.5 + vol_ratio * 2.0
        rows.append({"Stock": symbol.removesuffix(".NS"), "Sector": ", ".join(sectors), "Sector zone": ", ".join(sz),
                     "Microsector": ", ".join(micros), "Microsector zone": ", ".join(mz),
                     "Price": price, "EMA 20": ema, "Volume ratio": vol_ratio,
                     "Relative strength vs NIFTY 500 (pp)": relative, "Prior 20D low": low20,
                     "Breakdown depth %": depth, "Fresh breakdown date": clean.index[-1].strftime("%d %b %Y"),
                     "Confirmation status": "Confirmed · all 6 checks", "Breakdown strength score": score})
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["Breakdown strength score", "Relative strength vs NIFTY 500 (pp)", "Volume ratio"],
                                    ascending=[False, True, False]).reset_index(drop=True)
        result.insert(0, "Rank", range(1, len(result) + 1))
    else:
        result = pd.DataFrame(columns=["Rank", "Stock", "Sector", "Sector zone", "Microsector", "Microsector zone",
                                       "Price", "EMA 20", "Volume ratio", "Relative strength vs NIFTY 500 (pp)",
                                       "Prior 20D low", "Breakdown depth %", "Fresh breakdown date",
                                       "Confirmation status", "Breakdown strength score"])
    status = publish_dataset("fresh-breakdown", result,
        {"universe": "221 canonical F&O stocks", "qualifying_stocks": len(result),
         "benchmark": "NIFTY 500", "benchmark_1m_return_pct": benchmark_return,
         "fyers_primary": False, "price_source": "Yahoo Finance fallback",
         "fyers_count": fyers_count, "yahoo_fallback_attempts": yahoo_count,
         "confirmation": "All six existing strict checks required"}, 0)
    return status


def main():
    now = datetime.now(IST)
    if now.weekday() >= 5:
        print("Weekend: scheduled market-data publication skipped.")
        return
    master = pd.read_csv(MASTER_CSV)
    if len(master) != 221 or master["Symbol"].astype(str).str.upper().nunique() != 221:
        raise RuntimeError("Canonical master validation failed: expected 221 unique F&O stocks.")
    if master["Sector"].nunique() != 11 or master["Microsector"].nunique() != 54:
        raise RuntimeError("Canonical taxonomy validation failed: expected 11 sectors and 54 microsectors.")
    baskets, metadata, canonical_master = load_canonical_microsectors()
    if len(canonical_master) != 221:
        raise RuntimeError("Runtime canonical master validation failed.")
    sector_zones, micro_zones, rotation_results = _publish_rotation(baskets, canonical_master)
    momentum_results = _publish_momentum(canonical_master, sector_zones, micro_zones, now)
    breakdown_result = _publish_fresh_breakdown(baskets, canonical_master, sector_zones, micro_zones)
    results = rotation_results + momentum_results + [breakdown_result]
    for ok, message in results:
        print(("OK: " if ok else "ERROR: ") + message)
    if not all(ok for ok, _ in results):
        raise RuntimeError("One or more scheduled public datasets failed to publish.")
    print(json.dumps({"status": "success", "published_at": now.isoformat(),
                      "datasets": ["sector-rotation", "microsector-rotation", "stock-rotation",
                                   "momentum-daily", "momentum-weekly", "fresh-breakdown"],
                      "hvq_ppv": "manual refresh only; FYERS scheduled authentication not configured"}, indent=2))


if __name__ == "__main__":
    main()
