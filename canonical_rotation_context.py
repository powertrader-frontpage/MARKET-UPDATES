"""Shared Canonical rotation context for pages outside Main Dashboard.

Uses the same source universe and classification rules as Main Dashboard.
Missing source history remains missing; no proxy zones are fabricated.
"""
from __future__ import annotations

import pandas as pd
import yfinance as yf
import streamlit as st

from canonical_microsector_runtime import load_canonical_runtime

OFFICIAL_TICKERS = {
    "IT": "^CNXIT", "Pharma": "^CNXPHARMA", "Auto": "^CNXAUTO",
    "Metal": "^CNXMETAL", "Energy": "^CNXENERGY", "FMCG": "^CNXFMCG",
    "Realty": "^CNXREALTY", "Financial Services": "NIFTY_FIN_SERVICE.NS",
    "PSU Bank": "^CNXPSUBANK", "Media": "^CNXMEDIA", "Infrastructure": "^CNXINFRA",
    "Consumption": "^CNXCONSUM",
}
OFFICIAL_TO_PARENT = {
    "IT": "Information Technology",
    "Auto": "Automobile and Auto Components",
    "Metal": "Metals & Mining",
    "FMCG": "Fast Moving Consumer Goods",
    "Realty": "Realty",
    "Financial Services": "Financial Services",
    "Media": "Media Entertainment & Publication",
}


def _close(raw: pd.DataFrame, ticker: str) -> pd.Series:
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            if (ticker, "Close") in raw.columns:
                s = raw[(ticker, "Close")]
            elif ("Close", ticker) in raw.columns:
                s = raw[("Close", ticker)]
            else:
                return pd.Series(dtype=float)
        elif "Close" in raw.columns:
            s = raw["Close"]
        else:
            return pd.Series(dtype=float)
        s = pd.to_numeric(s, errors="coerce").dropna()
        s.index = pd.to_datetime(s.index).tz_localize(None)
        return s[~s.index.duplicated(keep="last")].sort_index()
    except Exception:
        return pd.Series(dtype=float)


def _zone(rel1: float, rel3: float) -> str:
    if rel3 >= 0 and rel1 >= 0:
        return "Leading"
    if rel3 >= 0 and rel1 < 0:
        return "Weakening"
    if rel3 < 0 and rel1 >= 0:
        return "Improving"
    return "Lagging"


@st.cache_data(ttl=900, show_spinner=False)
def _download_rotation_history(symbols: tuple[str, ...], official: tuple[str, ...]):
    tickers = list(dict.fromkeys([*symbols, "^NSEI", *official]))
    try:
        return yf.download(
            tickers, period="1y", interval="1d", group_by="ticker",
            auto_adjust=True, progress=False, threads=False
        )
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=900, show_spinner=False)
def _build_rotation_maps(_basket_signature: tuple, symbols: tuple[str, ...], official: tuple[str, ...]):
    raw = _download_rotation_history(symbols, official)
    if raw.empty:
        return {}, {}, {}, "Yahoo Finance returned no daily history for Canonical rotation context."

    benchmark = _close(raw, "^NSEI")
    if benchmark.empty:
        return {}, {}, {}, "NIFTY 50 benchmark history is unavailable; rotation zones are withheld."

    # Match Main Dashboard's canonical microsector model: equal-weight average
    # of available member returns, compared with the same NIFTY 50 windows.
    micro_zones, micro_weekly = {}, {}
    for name, parent, members in _basket_signature:
        returns_1m, returns_3m, returns_1w = [], [], []
        for symbol in members:
            close = _close(raw, symbol)
            if len(close) < 60:
                continue
            aligned = pd.concat([close.rename("stock"), benchmark.rename("bench")], axis=1).dropna()
            if len(aligned) < 2:
                continue
            s, b = aligned["stock"], aligned["bench"]
            n1, n3 = min(22, len(s)), min(64, len(s))
            nb1, nb3 = min(22, len(b)), min(64, len(b))
            returns_1m.append((s.iloc[-1] / s.iloc[-n1] - 1) * 100)
            returns_3m.append((s.iloc[-1] / s.iloc[-n3] - 1) * 100)
            returns_1w.append((s.iloc[-1] / s.iloc[-min(6, len(s))] - 1) * 100)
        if not returns_1m:
            continue
        avg1, avg3 = sum(returns_1m) / len(returns_1m), sum(returns_3m) / len(returns_3m)
        bench1 = (benchmark.iloc[-1] / benchmark.iloc[-min(22, len(benchmark))] - 1) * 100
        bench3 = (benchmark.iloc[-1] / benchmark.iloc[-min(64, len(benchmark))] - 1) * 100
        micro_zones[name] = _zone(avg1 - bench1, avg3 - bench3)
        bench1w = (benchmark.iloc[-1] / benchmark.iloc[-min(6, len(benchmark))] - 1) * 100
        micro_weekly[name] = (sum(returns_1w) / len(returns_1w)) - bench1w

    # Official index zones use the approved 20-session RS average and dual
    # 5/10-session momentum rule. No constituent proxy is used here.
    sector_zones, sector_weekly = {}, {}
    for sector, ticker in OFFICIAL_TICKERS.items():
        close = _close(raw, ticker)
        aligned = pd.concat([close.rename("sector"), benchmark.rename("bench")], axis=1).dropna()
        if len(aligned) < 20:
            continue
        ratio = aligned["sector"] / aligned["bench"]
        avg20 = ratio.rolling(20, min_periods=20).mean()
        mom5, mom10 = ratio.pct_change(5) * 100, ratio.pct_change(10) * 100
        last_zone = None
        for above, m5, m10 in zip(ratio >= avg20, mom5, mom10):
            if pd.isna(above) or pd.isna(m5) or pd.isna(m10):
                continue
            if m5 > 0 and m10 > 0:
                last_zone = "Leading" if above else "Improving"
            elif m5 < 0 and m10 < 0:
                last_zone = "Weakening" if above else "Lagging"
        parent = OFFICIAL_TO_PARENT.get(sector)
        if parent and last_zone:
            sector_zones[parent] = last_zone
            if len(aligned) >= 6:
                sector_weekly[parent] = (
                    (aligned["sector"].iloc[-1] / aligned["sector"].iloc[-6] - 1)
                    - (aligned["bench"].iloc[-1] / aligned["bench"].iloc[-6] - 1)
                ) * 100
    return sector_zones, micro_zones, {**sector_weekly, **{f"__MICRO__{k}": v for k, v in micro_weekly.items()}}, ""


def ensure_canonical_rotation_context(micro_sectors: dict) -> tuple[bool, str]:
    """Populate this Streamlit session with the shared canonical rotation maps."""
    try:
        symbols = tuple(sorted({str(s) for _, members in micro_sectors.values() for s in members}))
        basket_signature = tuple(
            (str(name), str(parent), tuple(sorted(str(s) for s in members)))
            for name, (parent, members) in sorted(micro_sectors.items())
        )
        sector_zones, micro_zones, strengths, error = _build_rotation_maps(
            basket_signature, symbols, tuple(sorted(set(OFFICIAL_TICKERS.values())))
        )
        if error:
            return False, error
        st.session_state["master_sector_rotation_zones"] = sector_zones
        st.session_state["master_microsector_rotation_zones"] = micro_zones
        st.session_state["master_sector_rotation_weekly_strength"] = {
            k: v for k, v in strengths.items() if not k.startswith("__MICRO__")
        }
        st.session_state["master_microsector_rotation_weekly_strength"] = {
            k.removeprefix("__MICRO__"): v for k, v in strengths.items() if k.startswith("__MICRO__")
        }
        st.session_state["master_sector_rotation_asof"] = str(_download_rotation_history(
            symbols, tuple(sorted(set(OFFICIAL_TICKERS.values())))
        ).index.max()) if not _download_rotation_history(symbols, tuple(sorted(set(OFFICIAL_TICKERS.values())))).empty else ""
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
