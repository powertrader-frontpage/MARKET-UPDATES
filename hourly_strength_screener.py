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
    """Reuse the NSE 500 screener's exact weekly Stage and RS results when available."""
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
    """Classify volume bars, splitting low-volume grey bars by price-candle body colour."""
    opens = pd.to_numeric(frame["Open"], errors="coerce")
    closes = pd.to_numeric(frame["Close"], errors="coerce")
    volumes = pd.to_numeric(frame["Volume"], errors="coerce")
    volume_sma50 = volumes.rolling(50, min_periods=50).mean()
    labels = []
    for i in range(len(frame)):
        if i == 0 or pd.isna(closes.iloc[i]) or pd.isna(closes.iloc[i - 1]) or pd.isna(volumes.iloc[i]) or pd.isna(opens.iloc[i]):
            labels.append("Grey · Neutral")
            continue
        up_hour = closes.iloc[i] > closes.iloc[i - 1]
        down_hour = closes.iloc[i] < closes.iloc[i - 1]
        green_price = closes.iloc[i] > opens.iloc[i]
        red_price = closes.iloc[i] < opens.iloc[i]
        if up_hour:
            # TradingView's published definition uses the prior 10 chart bars,
            # then compares the current up-bar volume with the highest down-bar
            # volume found inside that 10-bar window (not the last 10 down-bars).
            window_start = max(0, i - 10)
            prior_window_closes = closes.iloc[window_start:i]
            prior_window_volumes = volumes.iloc[window_start:i]
            prior_window_down = prior_window_volumes[
                closes.diff().iloc[window_start:i] < 0
            ].dropna()
            is_ppv = (
                len(prior_window_down) > 0
                and volumes.iloc[i] > prior_window_down.max()
            )
            if is_ppv:
                labels.append("Dark blue · PPV")
            elif pd.notna(volume_sma50.iloc[i]) and volumes.iloc[i] > volume_sma50.iloc[i]:
                labels.append("Light blue")
            elif green_price:
                labels.append("Grey · Green price")
            elif red_price:
                labels.append("Grey · Red price")
            else:
                labels.append("Grey · Neutral")
        elif down_hour and pd.notna(volume_sma50.iloc[i]) and volumes.iloc[i] > volume_sma50.iloc[i]:
            labels.append("Red")
        elif pd.notna(volume_sma50.iloc[i]) and volumes.iloc[i] < (volume_sma50.iloc[i] / 5):
            labels.append("Orange · Dry")
        elif green_price:
            labels.append("Grey · Green price")
        elif red_price:
            labels.append("Grey · Red price")
        else:
            labels.append("Grey · Neutral")
    return pd.Series(labels, index=frame.index)


def _base_setup_for_symbol(frame: pd.DataFrame) -> dict | None:
    """Find a compact hourly base or a breakout from the immediately preceding base."""
    # Keep enough history for the 50-hour volume average and prior 10-bar PPV window.
    frame = frame.sort_values("Datetime").drop_duplicates("Datetime").tail(120).copy()
    for col in ("High", "Low", "Close", "Volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["High", "Low", "Close", "Volume"]).reset_index(drop=True)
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
def _rotation_zone_lookup(sector_tickers: tuple, micro_members: tuple):
    """Reuse the daily/weekly rotation-zone definitions used by the terminal's rotation tabs."""
    micro_symbols = sorted({symbol for _, _, symbols in micro_members for symbol in symbols})
    all_tickers = sorted({ticker for _, ticker in sector_tickers} | set(micro_symbols) | {"^NSEI", "^CRSLDX"})
    try:
        raw = yf.download(all_tickers, period="6mo", interval="1d", auto_adjust=False,
                          group_by="ticker", threads=False, progress=False, timeout=35)
    except Exception:
        return {}, {}
    def close_for(ticker):
        try:
            frame = raw[ticker] if isinstance(raw.columns, pd.MultiIndex) and ticker in raw.columns.get_level_values(0) else raw.xs(ticker, axis=1, level=1) if isinstance(raw.columns, pd.MultiIndex) and ticker in raw.columns.get_level_values(1) else raw
            close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
            index = pd.DatetimeIndex(pd.to_datetime(close.index))
            if index.tz is not None:
                index = index.tz_localize(None)
            close.index = index.normalize()
            return close[~close.index.duplicated(keep="last")].sort_index()
        except Exception:
            return pd.Series(dtype=float)

    nifty = close_for("^NSEI")
    if nifty.empty:
        nifty = close_for("^CRSLDX")
    broad = {}
    for name, ticker in sector_tickers:
        sec = close_for(ticker)
        aligned = pd.concat([sec.rename("sector"), nifty.rename("nifty")], axis=1).dropna()
        if len(aligned) < 12:
            continue
        relative = aligned["sector"] / aligned["nifty"] * 100
        rs_mean = relative.rolling(20, min_periods=8).mean()
        rs_momentum = relative.pct_change(5) * 100
        if pd.isna(rs_mean.iloc[-1]) or pd.isna(rs_momentum.iloc[-1]):
            continue
        strong = relative.iloc[-1] >= rs_mean.iloc[-1]
        accelerating = rs_momentum.iloc[-1] >= 0
        broad[name] = ("Leading" if strong and accelerating else
                       "Weakening" if strong else "Improving" if accelerating else "Lagging")

    micro = {}
    for name, group, symbols in micro_members:
        constituent_returns = []
        for symbol in symbols:
            close = close_for(symbol)
            if len(close) < 22:
                continue
            last = float(close.iloc[-1])
            ret1 = (last / float(close.iloc[-min(22, len(close))]) - 1) * 100
            ret3 = (last / float(close.iloc[-min(64, len(close))]) - 1) * 100 if len(close) >= 64 else np.nan
            constituent_returns.append((ret1, ret3))
        if len(constituent_returns) < 3 or len(nifty) < 22:
            continue
        avg1 = float(np.nanmean([item[0] for item in constituent_returns]))
        avg3 = float(np.nanmean([item[1] for item in constituent_returns])) if any(pd.notna(item[1]) for item in constituent_returns) else np.nan
        bench1 = (float(nifty.iloc[-1]) / float(nifty.iloc[-22]) - 1) * 100
        bench3 = (float(nifty.iloc[-1]) / float(nifty.iloc[-min(64, len(nifty))]) - 1) * 100 if len(nifty) >= 64 else np.nan
        rel1 = avg1 - bench1
        rel3 = avg3 - bench3 if pd.notna(avg3) and pd.notna(bench3) else np.nan
        if pd.notna(rel1) and pd.notna(rel3):
            micro[name] = ("Leading" if rel3 >= 0 and rel1 >= 0 else
                           "Weakening" if rel3 >= 0 else
                           "Improving" if rel1 >= 0 else "Lagging")
    return broad, micro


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
    """Attach broad-sector and microsector names with their independent rotation zones."""
    broad, micro = _rotation_zone_lookup(
        tuple(sorted(sector_tickers.items())),
        tuple((name, group, tuple(symbols)) for name, (group, symbols) in sorted(micro_sectors.items()))
    )
    symbol_to_micro = {}
    for name, (_, symbols) in sorted(micro_sectors.items()):
        for symbol in symbols:
            symbol_to_micro.setdefault(symbol.replace(".NS", ""), []).append(name)

    sector_aliases = {
        "Information Technology": "IT", "IT Services": "IT",
        "Pharmaceuticals": "Pharma", "Healthcare": "Pharma",
        "Automobile": "Auto", "Automobiles": "Auto",
        "Automobile and Auto Components": "Auto",
        "Metals & Mining": "Metal", "Metals": "Metal",
        "Oil Gas & Consumable Fuels": "Energy", "Oil & Gas": "Energy",
        "FMCG": "FMCG", "Consumer Goods": "FMCG",
        "Fast Moving Consumer Goods": "FMCG",
        "Real Estate": "Realty", "Financials": "Financial Services",
        "Media": "Media", "Media Entertainment & Publication": "Media",
        "Capital Goods": "Infrastructure",
    }
    rows = []
    zone_order = {"Leading": 0, "Improving": 1, "Weakening": 2, "Lagging": 3}
    industry_members = tuple(
        (str(industry), tuple(sorted(group["Symbol"].dropna().astype(str).unique())))
        for industry, group in result.groupby("Sector")
        if str(industry).strip() and sector_aliases.get(str(industry).strip(), str(industry).strip()) not in broad
    )
    industry_zones = _industry_rotation_zone_lookup(industry_members)
    for _, row in result.iterrows():
        symbol = str(row.get("Symbol", "")).strip()
        sector_name = str(row.get("Sector", "")).strip() or "Unavailable"
        broad_key = sector_aliases.get(sector_name, sector_name)
        sector_zone = broad.get(broad_key)
        if sector_zone is None:
            # For industries without a dedicated tracked index, use the median
            # performance of their available hourly-universe constituents.
            sector_zone = industry_zones.get(sector_name, "Insufficient Data")

        # A stock can be present in more than one configured microsector.
        # Select the strongest available membership for its displayed microsector label.
        configured_memberships = symbol_to_micro.get(symbol, [])
        memberships = [(name, micro[name]) for name in configured_memberships if name in micro]
        if memberships:
            micro_name, micro_zone = min(
                memberships, key=lambda item: zone_order.get(item[1], 99)
            )
        elif configured_memberships:
            # The stock is mapped, but its group did not have enough valid price
            # history to calculate a rotation zone. Do not mislabel it as unmapped.
            micro_name, micro_zone = configured_memberships[0], "Insufficient Data"
        else:
            micro_name, micro_zone = "Unmapped", "Unmapped"

        rows.append((sector_name, sector_zone, micro_name, micro_zone))

    out = result.copy()
    out["Sector"] = [x[0] for x in rows]
    out["Sector strength"] = [x[1] for x in rows]
    out["Microsector"] = [x[2] for x in rows]
    out["Microsector strength"] = [x[3] for x in rows]
    return out


def render_hourly_strength_screener(sector_tickers: dict, micro_sectors: dict):
    st.title("1-Hour Price–Volume Strength Screener")
    st.caption("NSE 500 · Completed 60-minute candles only · Yahoo Finance intraday data · Research watchlist, not a buy signal")
    st.info("This page is independent of the weekly Stage 2 screener. It looks for hourly demand and momentum, including stocks that may still be in weekly Stage 1.")

    try:
        universe = _nse500_universe()
    except Exception as exc:
        st.error("The Nifty 500 constituent list could not be fetched. The hourly scanner has stopped safely instead of crashing. Please retry shortly; the official Nifty Indices CSV and NSE API are both attempted. (" + str(exc) + ")")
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
        st.warning(f"Weekly stage / RS context is temporarily unavailable. Hourly download is paused to avoid fetching an unfiltered NSE 500 universe. ({type(exc).__name__})")
    eligible_stages = ["Stage 1 · Base", "Stage 2 · Uptrend"]
    if not stage_map:
        st.info("Weekly Stage 1/Stage 2 data is not available yet. Load the weekly NSE 500 screener first, then return here.")
        return

    eligible_symbols = {symbol for symbol, stage in stage_map.items() if stage in eligible_stages}
    eligible_universe = universe[universe["Symbol"].astype(str).isin(eligible_symbols)].copy()
    tickers = tuple(eligible_universe["Ticker"].dropna().astype(str).unique())
    if not tickers:
        st.info("No NSE 500 stocks currently have a confirmed weekly Stage 1 or Stage 2 classification.")
        return

    refresh = st.button("↻ Refresh hourly data", key="hourly_strength_refresh")
    if refresh:
        _download_hourly.clear()

    with st.spinner(f"Loading completed 1-hour candles for {len(tickers)} weekly Stage 1/2 stocks (from NSE 500)…"):
        data, failures = _download_hourly(tickers)
    if data.empty:
        st.error("No usable hourly OHLCV data was returned. The source may be temporarily unavailable or throttling requests. No sample data is shown.")
        return

    completed = _completed_bars(data)
    if completed.empty:
        st.warning("No completed hourly candles are available yet. Check again after the next hourly candle closes.")
        return

    lookup = eligible_universe.set_index("Ticker")[["Symbol", "Company", "Sector", "Industry"]].to_dict("index")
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
        st.info("No NSE 500 stocks with a confirmed weekly Stage 1 or Stage 2 classification are available.")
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
        cols = ["Symbol", "Sector", "Microsector", "RS Rank (1–99)", "Weekly Stage",
                "Price", "Signal", "1H Volume / Prior 20H Avg",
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
                "Insufficient Data": "background-color: #374151; color: #d1d5db;",
                "Unmapped": "background-color: #4b5563; color: #e5e7eb;",
            }
            return colors.get(str(value), "")

        def _style_strength_names(row):
            return [
                _zone_style(row.get("Sector strength")) if col == "Sector" else
                _zone_style(row.get("Microsector strength")) if col == "Microsector" else ""
                for col in row.index
            ]

        styled_view = view[cols + ["Sector strength", "Microsector strength"]].style.apply(
            _style_strength_names, axis=1
        ).hide(axis="columns", subset=["Sector strength", "Microsector strength"])
        st.dataframe(styled_view, use_container_width=True, hide_index=True, height=560)
        st.download_button("Download hourly strength watchlist (CSV)", view[cols].to_csv(index=False).encode("utf-8"),
                           "nse500_1h_price_volume_strength.csv", "text/csv", key="download_hourly_strength")

    st.divider()
    st.subheader("Hourly Base Formation & Pocket Pivot Scanner")
    st.caption("12 completed 1-hour candles · Dark blue = PPV · Light blue = up-hour above 50-hour volume SMA · Red = down-hour above 50-hour volume SMA · Orange = volume below 1/5 of 50-hour SMA · Grey split by green/red/neutral price-candle body")
    st.info("PPV: an up-hour whose volume exceeds the highest down-hour volume within the previous 10 chart bars. Light blue: other up-hours above the 50-hour volume SMA. Red: down-hours above the 50-hour volume SMA. Orange: volume below 1/5 of the 50-hour volume SMA. Remaining grey bars are split by price-candle body. Only dark-blue PPV and light-blue high-up bars count toward total blue qualification.")
    # Reuse the same sector-rotation strength already calculated for the full hourly universe.
    sector_strength_map = (
        result.groupby("Sector")["Sector strength"].first().to_dict()
        if "Sector strength" in result.columns else {}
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
            "Sector strength": sector_strength_map.get(meta.get("Sector", "Unclassified"), "Unavailable"),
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
            ).hide(axis="columns", subset=["Sector strength"])
            st.dataframe(styled_base, use_container_width=True, hide_index=True, height=440)
            st.download_button(
                "Download hourly base & PPV watchlist (CSV)",
                base_result.to_csv(index=False).encode("utf-8"),
                "nse500_hourly_base_pocket_pivot_watchlist.csv", "text/csv",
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
        "Sector strength uses tracked sector indices where available. Other industry groups use the median 1M/3M return "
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
