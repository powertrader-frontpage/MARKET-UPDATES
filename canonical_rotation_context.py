"""Shared Canonical rotation context for pages outside Main Dashboard.

The F&O master supplies all stock and sector membership. Existing rotation
thresholds and momentum rules are retained; benchmark history remains external.
"""
from __future__ import annotations

import pandas as pd
import yfinance as yf
import streamlit as st

from canonical_microsector_runtime import load_canonical_runtime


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
def _download_rotation_history(symbols: tuple[str, ...], official: tuple[str, ...] = ()):
    tickers = list(dict.fromkeys([*symbols, "^NSEI", *official]))
    try:
        return yf.download(
            tickers, period="1y", interval="1d", group_by="ticker",
            auto_adjust=True, progress=False, threads=False
        )
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=900, show_spinner=False)
def _build_rotation_maps(_basket_signature: tuple, symbols: tuple[str, ...], official: tuple[str, ...] = ()):
    raw = _download_rotation_history(symbols, official)
    if raw.empty:
        return {}, {}, {}, "Yahoo Finance returned no daily history for F&O rotation context."
    benchmark = _close(raw, "^NSEI")
    if benchmark.empty:
        return {}, {}, {}, "NIFTY 50 benchmark history is unavailable; rotation zones are withheld."

    micro_zones, micro_weekly = {}, {}
    sector_members = {}
    for name, parent, members in _basket_signature:
        sector_members.setdefault(parent, set()).update(members)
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

    # Retain the existing 20-session RS average and dual 5/10-session
    # momentum zone rules, now calculated on equal-weight F&O sector baskets.
    sector_zones, sector_weekly = {}, {}
    for sector, members in sorted(sector_members.items()):
        rebased = []
        for symbol in sorted(members):
            close = _close(raw, symbol)
            aligned = pd.concat([close.rename("stock"), benchmark.rename("bench")], axis=1).dropna()
            if len(aligned) < 20:
                continue
            rebased.append((aligned["stock"] / aligned["stock"].iloc[0] * 100).rename(symbol))
        if not rebased:
            continue
        sector_index = pd.concat(rebased, axis=1).mean(axis=1).dropna()
        aligned = pd.concat([sector_index.rename("sector"), benchmark.rename("bench")], axis=1).dropna()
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
        if last_zone:
            sector_zones[sector] = last_zone
            if len(aligned) >= 6:
                sector_weekly[sector] = (
                    (aligned["sector"].iloc[-1] / aligned["sector"].iloc[-6] - 1)
                    - (aligned["bench"].iloc[-1] / aligned["bench"].iloc[-6] - 1)
                ) * 100
    return sector_zones, micro_zones, {**sector_weekly, **{f"__MICRO__{k}": v for k, v in micro_weekly.items()}}, ""


def ensure_canonical_rotation_context(micro_sectors: dict) -> tuple[bool, str]:
    """Populate this Streamlit session with the shared F&O rotation maps."""
    try:
        symbols = tuple(sorted({str(s) for _, members in micro_sectors.values() for s in members}))
        basket_signature = tuple(
            (str(name), str(parent), tuple(sorted(str(s) for s in members)))
            for name, (parent, members) in sorted(micro_sectors.items())
        )
        sector_zones, micro_zones, strengths, error = _build_rotation_maps(
            basket_signature, symbols, ()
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
        history = _download_rotation_history(symbols, ())
        st.session_state["master_sector_rotation_asof"] = str(history.index.max()) if not history.empty else ""
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
