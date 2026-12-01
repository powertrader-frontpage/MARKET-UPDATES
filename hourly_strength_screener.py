from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
HOURLY_TTL_SECONDS = 900
WEEKLY_STAGES = ["Stage 1 · Base", "Stage 2 · Uptrend", "Stage 3 · Top", "Stage 4 · Downtrend"]


def _weekly_stage_and_rs_lookup(fyers_app_id: str, fyers_access_token: str):
    """Reuse the F&O Universe screener's exact weekly Stage and RS results when available."""
    results = st.session_state.get("nse500_rs_stage_results")
    if not isinstance(results, pd.DataFrame) or results.empty or not {"Symbol", "Stage", "RS Rank"}.issubset(results.columns):
        from nse500_screener import _calculate
        results = _calculate(fyers_app_id, fyers_access_token)[0]
    if results is None or results.empty or not {"Symbol", "Stage", "RS Rank"}.issubset(results.columns):
        return {}, {}
    symbols = results["Symbol"].astype(str).str.replace(".NS", "", regex=False)
    stage_map = dict(zip(symbols, results["Stage"].astype(str)))
    rs_map = dict(zip(symbols, pd.to_numeric(results["RS Rank"], errors="coerce")))
    return stage_map, rs_map


@st.cache_data(ttl=86400, show_spinner=False)
def _nse500_universe():
    """Use the dashboard's final canonical master for every hourly stock label."""
    from canonical_microsector import load_canonical_microsectors
    _, _, master = load_canonical_microsectors()
    required = ["Symbol", "Company", "Sector", "Microsector", "Industry", "Yahoo_Symbol"]
    missing = [column for column in required if column not in master.columns]
    if missing:
        raise ValueError("Canonical master is missing hourly screener columns: " + ", ".join(missing))
    universe = master[required].copy()
    return universe.rename(columns={"Yahoo_Symbol": "Ticker"}).reset_index(drop=True)


def _download_hourly_batch(batch: tuple[str, ...]):
    """Download one Yahoo 60-minute batch and return its frames plus failed symbols."""
    parts = []
    failures = []
    try:
        raw = yf.download(
            tickers=list(batch), period="30d", interval="60m",
            auto_adjust=False, group_by="ticker", threads=False,
            progress=False, timeout=30, prepost=False,
        )
        if raw is None or raw.empty:
            return parts, list(batch)
        if isinstance(raw.columns, pd.MultiIndex):
            level0 = set(map(str, raw.columns.get_level_values(0)))
            level1 = set(map(str, raw.columns.get_level_values(1)))
            for ticker in batch:
                try:
                    frame = raw[ticker] if ticker in level0 else raw.xs(ticker, axis=1, level=1) if ticker in level1 else None
                    if frame is not None and {"Open", "High", "Low", "Close", "Volume"}.issubset(frame.columns):
                        frame = frame[["Open", "High", "Low", "Close", "Volume"]].copy()
                        frame["Ticker"] = ticker
                        parts.append(frame.reset_index().rename(columns={frame.index.name or "Datetime": "Datetime"}))
                    else:
                        failures.append(ticker)
                except Exception:
                    failures.append(ticker)
        elif len(batch) == 1 and {"Open", "High", "Low", "Close", "Volume"}.issubset(raw.columns):
            frame = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
            frame["Ticker"] = batch[0]
            parts.append(frame.reset_index().rename(columns={frame.index.name or "Datetime": "Datetime"}))
        else:
            failures.extend(batch)
    except Exception:
        failures.extend(batch)
    return parts, failures


@st.cache_data(ttl=HOURLY_TTL_SECONDS, show_spinner=False)
def _download_hourly(tickers: tuple[str, ...]):
    """Yahoo 60-minute OHLCV in small concurrent batches; cache the combined result."""
    from concurrent.futures import ThreadPoolExecutor

    batches = [tuple(tickers[start:start + 40]) for start in range(0, len(tickers), 40)]
    parts = []
    failures = []
    # A small fixed worker count reduces sequential network wait without flooding Yahoo.
    with ThreadPoolExecutor(max_workers=3) as executor:
        for batch_parts, batch_failures in executor.map(_download_hourly_batch, batches):
            parts.extend(batch_parts)
            failures.extend(batch_failures)
    if not parts:
        return pd.DataFrame(), sorted(set(failures))
    data = pd.concat(parts, ignore_index=True)
    if "Datetime" not in data.columns:
        date_col = next((c for c in data.columns if str(c).lower() in {"datetime", "date"}), None)
        if date_col:
            data = data.rename(columns={date_col: "Datetime"})
    data["Datetime"] = pd.to_datetime(data["Datetime"], errors="coerce")
    if data["Datetime"].dt.tz is None:
        data["Datetime"] = data["Datetime"].dt.tz_localize("UTC").dt.tz_convert(IST)
    else:
        data["Datetime"] = data["Datetime"].dt.tz_convert(IST)
    return data.dropna(subset=["Datetime", "Close"]).sort_values(["Ticker", "Datetime"]), sorted(set(failures))

def _completed_bars(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return data
    now = pd.Timestamp(datetime.now(IST))
    # Yahoo labels 60-minute candles by their opening timestamp. Exclude any bar
    # whose full 60 minutes have not elapsed; this also excludes the live candle.
    out = data[(data["Datetime"] + pd.Timedelta(minutes=60) <= now) & (data["Datetime"].dt.strftime("%H:%M") != "15:15")].copy()
    return out


def _classify_symbol(frame: pd.DataFrame) -> dict | None:
    frame = frame.sort_values("Datetime").drop_duplicates("Datetime").tail(30).copy()
    if len(frame) < 12:
        return None
    for col in ("Open", "High", "Low", "Close", "Volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(frame) < 12:
        return None

    recent = frame.tail(12).copy()
    prior_vol = frame["Volume"].shift(1).rolling(20, min_periods=10).mean().iloc[-1]
    last = recent.iloc[-1]
    volume_ratio = float(last["Volume"] / prior_vol) if pd.notna(prior_vol) and prior_vol > 0 else np.nan

    bullish = recent[recent["Close"] > recent["Open"]]["Volume"].sum()
    bearish = recent[recent["Close"] < recent["Open"]]["Volume"].sum()
    bull_bear_ratio = float(bullish / bearish) if bearish > 0 else (float("inf") if bullish > 0 else np.nan)
    bullish_count = int((recent["Close"] > recent["Open"]).sum())
    bearish_count = int((recent["Close"] < recent["Open"]).sum())

    highs = recent["High"].tail(6).to_numpy(dtype=float)
    lows = recent["Low"].tail(6).to_numpy(dtype=float)
    higher_highs = bool(np.all(np.diff(highs[-4:]) > 0))
    higher_lows = bool(np.all(np.diff(lows[-4:]) > 0))
    ema9 = frame["Close"].ewm(span=9, adjust=False).mean().iloc[-1]
    ema20 = frame["Close"].ewm(span=20, adjust=False, min_periods=12).mean().iloc[-1]
    momentum = bool(last["Close"] > ema9 and ema9 > ema20)

    # Compare average volume on green and red candles, not raw totals alone.
    avg_bull_vol = float(bullish / bullish_count) if bullish_count else 0.0
    avg_bear_vol = float(bearish / bearish_count) if bearish_count else np.nan
    quiet_pullbacks = bool(avg_bear_vol < avg_bull_vol) if pd.notna(avg_bear_vol) else False
    structure = higher_highs and higher_lows
    volume_confirm = (pd.notna(volume_ratio) and volume_ratio >= 1.3) or (pd.notna(bull_bear_ratio) and bull_bear_ratio >= 1.5 and quiet_pullbacks)

    if structure and momentum and volume_confirm and quiet_pullbacks:
        signal = "Strong"
    elif momentum and (volume_confirm or (bullish_count >= 7 and quiet_pullbacks)):
        signal = "Emerging"
    elif momentum and not quiet_pullbacks:
        signal = "Weakening"
    else:
        signal = "Developing"

    return {
        "Price": round(float(last["Close"]), 2),
        "Last completed candle": last["Datetime"].strftime("%d %b %H:%M"),
        "1H Volume / Prior 20H Avg": round(volume_ratio, 2) if pd.notna(volume_ratio) else np.nan,
        "Bull / Bear Volume": round(bull_bear_ratio, 2) if np.isfinite(bull_bear_ratio) else (np.inf if bull_bear_ratio == np.inf else np.nan),
        "Bullish candles (12H)": bullish_count,
        "Quiet pullbacks": "Yes" if quiet_pullbacks else "No",
        "Higher highs & lows": "Yes" if structure else "No",
        "EMA momentum": "Yes" if momentum else "No",
        "Signal": signal,
    }



def _pocket_pivot_labels(frame: pd.DataFrame) -> pd.Series:
    """Match TradingView volume colours using candle-body direction and prior-10 PPV."""
    opens = pd.to_numeric(frame["Open"], errors="coerce")
    closes = pd.to_numeric(frame["Close"], errors="coerce")
    volumes = pd.to_numeric(frame["Volume"], errors="coerce")
    volume_sma50 = volumes.rolling(50, min_periods=50).mean()
    labels = []

    for i in range(len(frame)):
        open_price = opens.iloc[i]
        close_price = closes.iloc[i]
        volume = volumes.iloc[i]
        sma50 = volume_sma50.iloc[i]
        if pd.isna(open_price) or pd.isna(close_price) or pd.isna(volume):
            labels.append("Grey · Neutral")
            continue

        green_price = close_price > open_price
        red_price = close_price < open_price

        # Dry volume is independent of candle direction.
        if pd.notna(sma50) and volume < (sma50 / 5):
            labels.append("Orange · Dry")
            continue

        if green_price:
            # PPV compares this green candle with red-body candle volumes
            # in the previous 10 chart bars.
            window_start = max(0, i - 10)
            prior_opens = opens.iloc[window_start:i]
            prior_closes = closes.iloc[window_start:i]
            prior_volumes = volumes.iloc[window_start:i]
            prior_red = (prior_closes < prior_opens) & prior_volumes.notna()
            prior_red_volumes = prior_volumes[prior_red]
            is_ppv = not prior_red_volumes.empty and volume > prior_red_volumes.max()
            if is_ppv:
                labels.append("Dark blue · PPV")
            elif pd.notna(sma50) and volume > sma50:
                labels.append("Light blue")
            else:
                labels.append("Grey · Green price")
        elif red_price:
            if pd.notna(sma50) and volume > sma50:
                labels.append("Red")
            else:
                labels.append("Grey · Red price")
        else:
            labels.append("Grey · Neutral")

    return pd.Series(labels, index=frame.index)


def _base_setup_for_symbol(frame: pd.DataFrame) -> dict | None:
    """Find a compact hourly base or a breakout from the immediately preceding base."""
    # Keep enough history for the 50-hour volume average and prior 10-bar PPV window.
    frame = frame.sort_values("Datetime").drop_duplicates("Datetime").tail(120).copy()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).reset_index(drop=True)
    if len(frame) < 13:
        return None

    # Evaluate the last 12 completed hours as a base; breakout tests the 12 hours before it.
    base = frame.tail(12).copy().reset_index(drop=True)
    labels = _pocket_pivot_labels(frame)
    base_labels = labels.iloc[-12:].reset_index(drop=True)
    blue_count = int(base_labels.isin(["Dark blue · PPV", "Light blue"]).sum())
    dark_count = int((base_labels == "Dark blue · PPV").sum())
    light_count = int((base_labels == "Light blue").sum())
    red_count = int((base_labels == "Red").sum())
    grey_green_count = int((base_labels == "Grey · Green price").sum())
    grey_red_count = int((base_labels == "Grey · Red price").sum())
    grey_neutral_count = int((base_labels == "Grey · Neutral").sum())
    dry_count = int((base_labels == "Orange · Dry").sum())
    blue_volume = float(base.loc[base_labels.isin(["Dark blue · PPV", "Light blue"]), "Volume"].sum())
    red_volume = float(base.loc[base_labels == "Red", "Volume"].sum())
    participation_ok = blue_count > red_count and blue_volume > red_volume

    base_high = float(base["High"].max())
    base_low = float(base["Low"].min())
    base_range_pct = ((base_high / base_low) - 1) * 100 if base_low > 0 else np.nan

    # Base formation is determined by 12-hour blue/red participation only.
    # Base-range and 6-vs-6 volume-contraction filters are intentionally not applied.
    # A breakout must close above the preceding 12-hour range on expanded volume.
    prior_base = frame.iloc[-13:-1].copy().reset_index(drop=True)
    prior_high = float(prior_base["High"].max())
    latest = frame.iloc[-1]
    prior_10_avg = frame["Volume"].iloc[-11:-1].mean()
    prior_labels = labels.iloc[-13:-1].reset_index(drop=True)
    prior_blue_count = int(prior_labels.isin(["Dark blue · PPV", "Light blue"]).sum())
    prior_red_count = int((prior_labels == "Red").sum())
    prior_blue_volume = float(prior_base.loc[prior_labels.isin(["Dark blue · PPV", "Light blue"]), "Volume"].sum())
    prior_red_volume = float(prior_base.loc[prior_labels == "Red", "Volume"].sum())
    prior_base_valid = (
        prior_blue_count > prior_red_count
        and prior_blue_volume > prior_red_volume
    )
    breakout = bool(prior_base_valid and latest["Close"] > prior_high and pd.notna(prior_10_avg)
                    and prior_10_avg > 0 and latest["Volume"] >= 1.3 * prior_10_avg)

    if breakout:
        setup = "Hourly Base Breakout"
    elif participation_ok:
        setup = "Hourly Base Forming"
    else:
        setup = "No qualifying base"

    latest_label = labels.iloc[-1]
    return {
        "Hourly setup": setup,
        "PPV bars (12H)": dark_count,
        "Light-blue bars (12H)": light_count,
        "Grey · Green price (12H)": grey_green_count,
        "Grey · Red price (12H)": grey_red_count,
        "Grey · Neutral (12H)": grey_neutral_count,
        "Dry bars (12H)": dry_count,
        "Red bars (12H)": red_count,
        "Blue bars % (12H)": round(blue_count / 12 * 100, 1),
        "Blue / Red volume": round(blue_volume / red_volume, 2) if red_volume > 0 else (np.inf if blue_volume > 0 else np.nan),
        "Base range %": round(base_range_pct, 2) if pd.notna(base_range_pct) else np.nan,
        "Latest volume bar": latest_label,
        "Last completed candle": latest["Datetime"].strftime("%d %b %H:%M"),
    }

@st.cache_data(ttl=21600, show_spinner=False)
def _rotation_zone_lookup(sector_members: tuple, micro_members: tuple):
    """Calculate sector and microsector zones from the same canonical stock universe."""
    all_symbols = sorted(
        {symbol for _, symbols in sector_members for symbol in symbols}
        | {symbol for _, _, symbols in micro_members for symbol in symbols}
    )
    all_tickers = sorted(set(all_symbols) | {"^NSEI", "^CRSLDX"})
    try:
        raw = yf.download(
            all_tickers, period="6mo", interval="1d", auto_adjust=False,
            group_by="ticker", threads=False, progress=False, timeout=35
        )
    except Exception:
        return {}, {}

    def close_for(ticker):
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if ticker in raw.columns.get_level_values(0):
                    frame = raw[ticker]
                elif ticker in raw.columns.get_level_values(1):
                    frame = raw.xs(ticker, axis=1, level=1)
                else:
                    return pd.Series(dtype=float)
            else:
                frame = raw
            close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
            index = pd.DatetimeIndex(pd.to_datetime(close.index))
            if index.tz is not None:
                index = index.tz_localize(None)
            close.index = index.normalize()
            return close[~close.index.duplicated(keep="last")].sort_index()
        except Exception:
            return pd.Series(dtype=float)

    benchmark = close_for("^NSEI")
    if benchmark.empty:
        benchmark = close_for("^CRSLDX")
    if len(benchmark) < 22:
        return {}, {}

    def group_zones(groups):
        zones = {}
        bench1 = (float(benchmark.iloc[-1]) / float(benchmark.iloc[-22]) - 1) * 100
        bench3 = (
            (float(benchmark.iloc[-1]) / float(benchmark.iloc[-64]) - 1) * 100
            if len(benchmark) >= 64 else np.nan
        )
        for name, symbols in groups:
            returns1, returns3 = [], []
            for symbol in symbols:
                close = close_for(symbol)
                if len(close) < 22:
                    continue
                returns1.append((float(close.iloc[-1]) / float(close.iloc[-22]) - 1) * 100)
                if len(close) >= 64:
                    returns3.append((float(close.iloc[-1]) / float(close.iloc[-64]) - 1) * 100)
            # Require at least three usable constituents and valid 1M/3M benchmark data.
            if len(returns1) < 3 or len(returns3) < 3 or pd.isna(bench3):
                continue
            rel1 = float(np.mean(returns1)) - bench1
            rel3 = float(np.mean(returns3)) - bench3
            zones[name] = (
                "Leading" if rel3 >= 0 and rel1 >= 0 else
                "Weakening" if rel3 >= 0 else
                "Improving" if rel1 >= 0 else "Lagging"
            )
        return zones

    return group_zones(sector_members), group_zones(
        tuple((name, symbols) for name, _parent, symbols in micro_members)
    )


@st.cache_data(ttl=21600, show_spinner=False)
def _industry_rotation_zone_lookup(industry_members: tuple):
    """Estimate industry rotation from the median return of its available hourly-universe constituents."""
    symbols = sorted({symbol for _, members in industry_members for symbol in members})
    if not symbols:
        return {}
    tickers = [symbol if symbol.endswith(".NS") else f"{symbol}.NS" for symbol in symbols]
    try:
        raw = yf.download(
            tickers + ["^CRSLDX"], period="6mo", interval="1d",
            auto_adjust=False, group_by="ticker", threads=False,
            progress=False, timeout=35
        )
    except Exception:
        return {}

    def _close(ticker):
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if ticker in raw.columns.get_level_values(0):
                    frame = raw[ticker]
                elif ticker in raw.columns.get_level_values(1):
                    frame = raw.xs(ticker, axis=1, level=1)
                else:
                    return pd.Series(dtype=float)
            else:
                frame = raw
            values = pd.to_numeric(frame["Close"], errors="coerce").dropna()
            idx = pd.DatetimeIndex(pd.to_datetime(values.index))
            if idx.tz is not None:
                idx = idx.tz_localize(None)
            values.index = idx.normalize()
            return values[~values.index.duplicated(keep="last")].sort_index()
        except Exception:
            return pd.Series(dtype=float)

    benchmark = _close("^CRSLDX")
    if len(benchmark) < 22:
        return {}
    benchmark_1m = (float(benchmark.iloc[-1]) / float(benchmark.iloc[-22]) - 1) * 100
    benchmark_3m = (float(benchmark.iloc[-1]) / float(benchmark.iloc[-min(64, len(benchmark))]) - 1) * 100 if len(benchmark) >= 64 else np.nan

    zones = {}
    for industry, members in industry_members:
        returns_1m, returns_3m = [], []
        for symbol in members:
            ticker = symbol if symbol.endswith(".NS") else f"{symbol}.NS"
            close = _close(ticker)
            if len(close) < 22:
                continue
            returns_1m.append((float(close.iloc[-1]) / float(close.iloc[-22]) - 1) * 100)
            if len(close) >= 64:
                returns_3m.append((float(close.iloc[-1]) / float(close.iloc[-64]) - 1) * 100)
        # Require a minimally useful cross-section; never infer an industry zone from one or two names.
        if len(returns_1m) < 3 or len(returns_3m) < 3 or pd.isna(benchmark_3m):
            continue
        relative_1m = float(np.median(returns_1m)) - benchmark_1m
        relative_3m = float(np.median(returns_3m)) - benchmark_3m
        zones[industry] = (
            "Leading" if relative_3m >= 0 and relative_1m >= 0 else
            "Weakening" if relative_3m >= 0 else
            "Improving" if relative_1m >= 0 else "Lagging"
        )
    return zones


def _sector_strength_columns(result: pd.DataFrame, sector_tickers: dict, micro_sectors: dict) -> pd.DataFrame:
    """Attach one canonical parent Sector and Microsector zone to every stock."""
    micro_members = tuple(
        (name, parent, tuple(symbols))
        for name, (parent, symbols) in sorted(micro_sectors.items())
    )
    sector_symbols = {}
    for _name, (parent, symbols) in micro_sectors.items():
        sector_symbols.setdefault(parent, set()).update(symbols)
    sector_members = tuple(
        (name, tuple(sorted(symbols)))
        for name, symbols in sorted(sector_symbols.items())
    )
    # Zones are sourced exclusively from the Main Dashboard's canonical
    # rotation maps. This page must not calculate a competing set of zones.
    sector_zones = st.session_state.get("master_sector_rotation_zones", {})
    micro_zones = st.session_state.get("master_microsector_rotation_zones", {})
    sector_weekly_strength = st.session_state.get("master_sector_rotation_weekly_strength", {})
    micro_weekly_strength = st.session_state.get("master_microsector_rotation_weekly_strength", {})

    symbol_to_micro = {
        symbol.replace(".NS", "").upper(): (name, parent)
        for name, (parent, symbols) in micro_sectors.items()
        for symbol in symbols
    }
    rows = []
    for _, row in result.iterrows():
        symbol = str(row.get("Symbol", "")).strip().upper()
        canonical = symbol_to_micro.get(symbol)
        if canonical is None:
            rows.append(("Unmapped", "Unmapped", "Unmapped", "Unmapped", np.nan, np.nan))
            continue
        micro_name, sector_name = canonical
        rows.append((
            sector_name,
            sector_zones.get(sector_name, "Insufficient data"),
            micro_name,
            micro_zones.get(micro_name, "Insufficient data"),
            sector_weekly_strength.get(sector_name, np.nan),
            micro_weekly_strength.get(micro_name, np.nan),
        ))

    out = result.copy()
    out["Sector"] = [item[0] for item in rows]
    out["Sector strength"] = [item[1] for item in rows]
    out["Microsector"] = [item[2] for item in rows]
    out["Microsector strength"] = [item[3] for item in rows]
    out["Sector 1W RS vs NIFTY 50 (pp)"] = [item[4] for item in rows]
    out["Microsector 1W RS vs NIFTY 50 (pp)"] = [item[5] for item in rows]
    return out


def render_hourly_strength_screener(sector_tickers: dict, micro_sectors: dict):
    st.title("1-Hour Price–Volume Strength Screener")
    st.caption("F&O Universe · Completed 60-minute candles only · Yahoo Finance intraday data · Research watchlist, not a buy signal")
    st.info("This page is independent of the weekly Stage 2 screener. It looks for hourly demand and momentum, including stocks that may still be in weekly Stage 1.")

    try:
        universe = _nse500_universe()
    except Exception as exc:
        st.error("The canonical F&O master could not be loaded. The hourly scanner has stopped safely instead of using a fallback universe. (" + str(exc) + ")")
        return

    # Resolve the existing weekly Stage 1/Stage 2 universe BEFORE requesting
    # intraday data. This avoids downloading hourly candles for stocks that
    # would be discarded from both hourly tables anyway.
    try:
        fyers_app_id = str(st.secrets.get("FYERS_APP_ID", "")).strip()
    except Exception:
        fyers_app_id = ""
    fyers_access_token = str(st.session_state.get("fyers_access_token", "") or "")
    try:
        stage_map, rs_map = _weekly_stage_and_rs_lookup(fyers_app_id, fyers_access_token)
    except Exception as exc:
        stage_map, rs_map = {}, {}
        st.warning(f"Weekly stage / RS context is temporarily unavailable. Hourly download is paused to avoid fetching an unfiltered F&O Universe universe. ({type(exc).__name__})")
    eligible_stages = ["Stage 1 · Base", "Stage 2 · Uptrend"]
    if not stage_map:
        st.info("Weekly Stage 1/Stage 2 data is not available yet. Load the weekly F&O Universe screener first, then return here.")
        return

    eligible_symbols = {symbol for symbol, stage in stage_map.items() if stage in eligible_stages}
    eligible_universe = universe[universe["Symbol"].astype(str).isin(eligible_symbols)].copy()
    tickers = tuple(eligible_universe["Ticker"].dropna().astype(str).unique())
    if not tickers:
        st.info("No F&O Universe stocks currently have a confirmed weekly Stage 1 or Stage 2 classification.")
        return

    refresh = st.button("↻ Refresh hourly data", key="hourly_strength_refresh")
    if refresh:
        _download_hourly.clear()

    with st.spinner(f"Loading completed 1-hour candles for {len(tickers)} weekly Stage 1/2 stocks (from F&O Universe)…"):
        data, failures = _download_hourly(tickers)
    if data.empty:
        st.error("No usable hourly OHLCV data was returned. The source may be temporarily unavailable or throttling requests. No sample data is shown.")
        return

    completed = _completed_bars(data)
    if completed.empty:
        st.warning("No completed hourly candles are available yet. Check again after the next hourly candle closes.")
        return

    lookup = eligible_universe.set_index("Ticker")[["Symbol", "Company", "Sector", "Microsector", "Industry"]].to_dict("index")
    rows = []
    for ticker, group in completed.groupby("Ticker", sort=False):
        metrics = _classify_symbol(group)
        if metrics is None:
            continue
        meta = lookup.get(ticker, {})
        rows.append({"Symbol": meta.get("Symbol", ticker), "Company": meta.get("Company", ""),
                     "Sector": meta.get("Sector", "Unclassified"), "Industry": meta.get("Industry", "Unclassified"),
                     **metrics})
    result = pd.DataFrame(rows)
    if result.empty:
        st.warning("Hourly history was returned, but not enough completed candles were available to classify stocks.")
        return

    # Use existing rotation zones where available. A failure in this optional context
    # must never prevent the core hourly screener from rendering.
    try:
        result = _sector_strength_columns(result, sector_tickers, micro_sectors)
        if not st.session_state.get("master_sector_rotation_zones") or not st.session_state.get("master_microsector_rotation_zones"):
            st.warning("Canonical rotation history is unavailable or insufficient for this session. Hourly stock signals remain available; missing sector and microsector strength labels are intentionally withheld.")
    except Exception as exc:
        result = result.copy()
        result["Sector strength"] = "Unavailable"
        result["Microsector"] = "Unavailable"
        result["Microsector strength"] = "Unavailable"
        st.warning(f"Sector-rotation context is temporarily unavailable; hourly stock signals are unaffected. ({type(exc).__name__})")

    result["Weekly Stage"] = result["Symbol"].astype(str).map(stage_map).fillna("Unavailable")
    # Show RS rank as reference information only; it is not used to filter or rank stocks.
    result["RS Rank (1–99)"] = result["Symbol"].astype(str).map(rs_map)
    result = result[result["Weekly Stage"].isin(eligible_stages)].copy()
    if result.empty:
        st.info("No F&O Universe stocks with a confirmed weekly Stage 1 or Stage 2 classification are available.")
        return

    latest = completed["Datetime"].max()
    st.caption(f"Latest completed candle in dataset: {latest.strftime('%d %b %Y, %I:%M %p IST')} · Stocks classified: {len(result)} / {len(tickers)} eligible Stage 1/2 stocks · Unavailable/failed tickers: {len(failures)}")
    if failures:
        st.caption("Some symbols did not return hourly history. Missing data is excluded, not replaced.")

    # Prioritise broad-sector rotation only. Microsector strength is displayed
    # as context and deliberately does not influence the row order.
    sector_order = {"Leading": 0, "Improving": 1, "Weakening": 2, "Lagging": 3, "Neutral": 4, "Unavailable": 5}
    signal_order = {"Strong": 0, "Emerging": 1, "Developing": 2, "Weakening": 3}
    result["_sector_rank"] = result["Sector strength"].map(sector_order).fillna(5)
    result["_signal_rank"] = result["Signal"].map(signal_order).fillna(4)
    result = result.sort_values(
        ["_sector_rank", "_signal_rank", "1H Volume / Prior 20H Avg", "Bull / Bear Volume"],
        ascending=[True, True, False, False]
    ).drop(columns=["_sector_rank", "_signal_rank"])
    selected = st.multiselect("Signal categories", ["Strong", "Emerging", "Developing", "Weakening"], default=["Strong", "Emerging"], key="hourly_strength_categories")
    selected_stages = st.multiselect("Weekly Weinstein stages", eligible_stages, default=eligible_stages, format_func=lambda value: value.replace(" · ", " — "), key="hourly_strength_weekly_stages")
    view = result[result["Signal"].isin(selected) & result["Weekly Stage"].isin(selected_stages)].copy()

    c1, c2, c3, c4 = st.columns(4)
    for col, signal in zip((c1, c2, c3, c4), ("Strong", "Emerging", "Developing", "Weakening")):
        col.metric(signal, int((result["Signal"] == signal).sum()))
    st.caption("Strong = higher-high/higher-low structure, EMA momentum, stronger bullish participation and quieter pullbacks. Emerging = improving momentum/volume without every structural condition. These are heuristic labels, not calibrated probabilities.")
    if view.empty:
        st.info("No stocks match the selected hourly signal categories.")
    else:
        cols = ["Symbol", "Sector", "Sector strength", "Sector 1W RS vs NIFTY 50 (pp)",
                "Microsector", "Microsector strength", "Microsector 1W RS vs NIFTY 50 (pp)",
                "RS Rank (1–99)", "Weekly Stage", "Price", "Signal", "1H Volume / Prior 20H Avg",
                "Bull / Bear Volume", "Bullish candles (12H)", "Quiet pullbacks",
                "Higher highs & lows", "EMA momentum", "Last completed candle"]
        def _zone_style(value):
            colors = {
                "Leading": "background-color: #14532d; color: #bbf7d0; font-weight: 700;",
                "Improving": "background-color: #164e63; color: #a5f3fc; font-weight: 700;",
                "Neutral": "background-color: #374151; color: #e5e7eb;",
                "Weakening": "background-color: #92400e; color: #fde68a; font-weight: 700;",
                "Lagging": "background-color: #7f1d1d; color: #fecaca; font-weight: 700;",
                "Unavailable": "background-color: #374151; color: #9ca3af;",
                "Insufficient data": "background-color: #374151; color: #d1d5db;",
                "Unmapped": "background-color: #4b5563; color: #e5e7eb;",
            }
            return colors.get(str(value), "")

        def _style_strength_names(row):
            return [
                _zone_style(row.get("Sector strength")) if col == "Sector" else
                _zone_style(row.get("Microsector strength")) if col == "Microsector" else ""
                for col in row.index
            ]

        styled_view = view[cols].style.apply(
            _style_strength_names, axis=1
        ).format({
            "Sector 1W RS vs NIFTY 50 (pp)": "{:+.2f}",
            "Microsector 1W RS vs NIFTY 50 (pp)": "{:+.2f}",
        })
        st.dataframe(styled_view, use_container_width=True, hide_index=True, height=560)
        st.download_button("Download hourly strength watchlist (CSV)", view[cols].to_csv(index=False).encode("utf-8"),
                           "nse500_1h_price_volume_strength.csv", "text/csv", key="download_hourly_strength")

    st.divider()
    st.subheader("Hourly Base Formation & Pocket Pivot Scanner")
    st.caption("12 completed 1-hour candles · Dark blue = PPV · Light blue = up-hour above 50-hour volume SMA · Red = down-hour above 50-hour volume SMA · Orange = volume below 1/5 of 50-hour SMA · Grey split by green/red/neutral price-candle body")
    st.info("PPV: an up-hour whose volume exceeds the highest down-hour volume within the previous 10 chart bars. Light blue: other up-hours above the 50-hour volume SMA. Red: down-hours above the 50-hour volume SMA. Orange: volume below 1/5 of the 50-hour volume SMA. Remaining grey bars are split by price-candle body. Only dark-blue PPV and light-blue high-up bars count toward total blue qualification.")
    # Reuse the same sector-rotation strength already calculated for the full hourly universe.
    # Reuse per-stock canonical rotation context so the base/PPV table shows
    # the same sector and microsector labels/zones as the hourly strength table.
    rotation_context_by_symbol = (
        result.set_index("Symbol")[["Sector strength", "Microsector", "Microsector strength"]].to_dict("index")
        if {"Sector strength", "Microsector", "Microsector strength"}.issubset(result.columns) else {}
    )
    base_rows = []
    for ticker, group in completed.groupby("Ticker", sort=False):
        setup_metrics = _base_setup_for_symbol(group)
        if setup_metrics is None:
            continue
        meta = lookup.get(ticker, {})
        symbol = str(meta.get("Symbol", ticker))
        base_rows.append({
            "Symbol": symbol,
            "Sector": meta.get("Sector", "Unclassified"),
            "Sector strength": rotation_context_by_symbol.get(symbol, {}).get("Sector strength", "Unavailable"),
            "Microsector": meta.get("Microsector", "Unclassified"),
            "Microsector strength": rotation_context_by_symbol.get(symbol, {}).get("Microsector strength", "Unavailable"),
            "Weekly Stage": stage_map.get(symbol, "Unavailable"),
            "RS Rank (1–99)": rs_map.get(symbol, np.nan),
            **setup_metrics,
        })
    base_result = pd.DataFrame(base_rows)
    if not base_result.empty:
        eligible_stages = ["Stage 1 · Base", "Stage 2 · Uptrend"]
        base_result = base_result[base_result["Weekly Stage"].isin(eligible_stages)].copy()
        base_view_choice = st.radio(
            "Hourly base view", ["Hourly Base Forming", "Hourly Base Breakout", "All qualifying setups"],
            index=2, horizontal=True, key="hourly_base_view_all_default"
        )
        if base_view_choice != "All qualifying setups":
            base_result = base_result[base_result["Hourly setup"] == base_view_choice]
        base_result = base_result[base_result["Hourly setup"].isin(["Hourly Base Forming", "Hourly Base Breakout"])]
        # A minimum of 4 blue bars out of the 12 completed candles is compulsory.
        # Colour tiers: Green 8-12, Blue 6-7, Orange 4-5. Fewer than 4 are excluded.
        base_result = base_result[base_result["PPV bars (12H)"] + base_result["Light-blue bars (12H)"] >= 4].copy()
        base_result["_blue_count"] = base_result["PPV bars (12H)"] + base_result["Light-blue bars (12H)"]
        base_result["_blue_tier"] = base_result["_blue_count"].map(
            lambda count: 0 if count >= 8 else 1 if count >= 6 else 2
        )
        base_result["_setup_rank"] = base_result["Hourly setup"].map({"Hourly Base Breakout": 0, "Hourly Base Forming": 1})
        base_result = base_result.sort_values(
            ["_blue_tier", "_blue_count", "_setup_rank", "Red bars (12H)", "Blue / Red volume"],
            ascending=[True, False, True, True, False], na_position="last"
        ).drop(columns=["_blue_tier", "_setup_rank", "_blue_count"])
        if base_result.empty:
            st.info("No qualifying hourly bases or breakouts match the selected view and weekly stages.")
        else:
            def _blue_tier_symbol_style(row, col):
                if col == "Sector":
                    return _zone_style(row.get("Sector strength", "Unavailable"))
                if col == "Microsector":
                    return _zone_style(row.get("Microsector strength", "Unavailable"))
                if col != "Symbol":
                    return ""
                blue_count = int(row.get("PPV bars (12H)", 0)) + int(row.get("Light-blue bars (12H)", 0))
                if blue_count >= 8:
                    return "color: #22c55e; font-weight: 800;"  # Green: 8-12
                if blue_count >= 6:
                    return "color: #3b82f6; font-weight: 800;"  # Blue: 6-7
                if blue_count >= 4:
                    return "color: #f59e0b; font-weight: 800;"  # Orange: 4-5
                return ""

            styled_base = base_result.style.apply(
                lambda row: [_blue_tier_symbol_style(row, col) for col in row.index],
                axis=1
            ).hide(axis="columns", subset=["Sector strength", "Microsector strength"])
            st.dataframe(styled_base, use_container_width=True, hide_index=True, height=440)
            st.download_button(
                "Download hourly base & PPV watchlist (CSV)",
                base_result.to_csv(index=False).encode("utf-8"),
                "fno_hourly_base_pocket_pivot_watchlist.csv", "text/csv",
                key="download_hourly_base_ppv"
            )
    else:
        st.info("Not enough completed hourly candles to evaluate base formation.")

    sector_summary = result.groupby("Sector").agg(
        Stocks=("Symbol", "count"),
        Strong=("Signal", lambda x: int((x == "Strong").sum())),
        Emerging=("Signal", lambda x: int((x == "Emerging").sum())),
        Sector_strength=("Sector strength", "first"),
    ).reset_index().rename(columns={"Sector_strength": "Sector strength"})
    sector_summary = sector_summary.sort_values(["Strong", "Emerging", "Stocks"], ascending=False)
    st.caption(
        "Stocks = eligible hourly-screened stocks in each sector. Strong and Emerging count the corresponding hourly signals. "
        "Sector and microsector strength use the canonical F&O stock baskets and the shared Main Dashboard rotation zones. "
        "of their available hourly-universe constituents versus NIFTY 500; at least three constituents with sufficient history are required. "
        "Insufficient Data means that minimum was not met. This context does not filter stocks or change hourly stock rankings."
    )

    def _style_sector_participation(row):
        zone_style = _zone_style(row.get("Sector strength", "Unavailable"))
        return [
            zone_style if column in ("Sector", "Sector strength") else ""
            for column in row.index
        ]

    with st.expander("Sector participation in hourly strength", expanded=False):
        styled_sector_summary = sector_summary.style.apply(_style_sector_participation, axis=1)
        st.dataframe(styled_sector_summary, use_container_width=True, hide_index=True)
