from __future__ import annotations

from datetime import datetime, timedelta, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf


BENCHMARK_STOCKS = {
    "CUPID": "Cupid Limited",
    "STLTECH": "Sterlite Technologies",
    "HFCL": "HFCL Limited",
    "LAURUSLABS": "Laurus Labs",
    "ATHERENERG": "Ather Energy",
    "WELCORP": "Welspun Corp",
}


@st.cache_data(ttl=21600, show_spinner=False)
def _history_batch(batch: tuple[str, ...]) -> pd.DataFrame:
    """Cache each Yahoo batch independently so completed batches survive interrupted runs."""
    frames = []
    try:
        raw = yf.download(batch, period="5y", interval="1d", auto_adjust=True, group_by="ticker",
                          threads=False, progress=False, actions=False)
        if raw is None or raw.empty:
            return pd.DataFrame()
        for ticker in batch:
            try:
                part = raw[ticker].copy() if isinstance(raw.columns, pd.MultiIndex) and ticker in raw.columns.get_level_values(0) else raw.copy()
                if "Close" not in part.columns:
                    continue
                part = part.reset_index()
                date_col = "Date" if "Date" in part.columns else "Datetime"
                if date_col not in part.columns:
                    continue
                part = part.rename(columns={date_col: "Date"})
                part["Date"] = pd.to_datetime(part["Date"], errors="coerce")
                for col in ["High", "Low", "Close", "Volume"]:
                    if col in part:
                        part[col] = pd.to_numeric(part[col], errors="coerce")
                if not {"High", "Low", "Close"}.issubset(part.columns):
                    continue
                if "Volume" not in part.columns:
                    part["Volume"] = np.nan
                part = part.dropna(subset=["Date", "High", "Low", "Close"])
                if not part.empty:
                    part["Ticker"] = ticker
                    frames.append(part[["Date", "Ticker", "High", "Low", "Close", "Volume"]])
            except Exception:
                continue
    except Exception:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _history_5y(symbols: tuple[str, ...]) -> pd.DataFrame:
    tickers = [f"{symbol}.NS" for symbol in symbols] + ["^CRSLDX"]
    frames = []
    for start in range(0, len(tickers), 80):
        batch = tuple(tickers[start:start + 80])
        part = _history_batch(batch)
        if not part.empty:
            frames.append(part)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def _weekly_stage_and_b1(daily: pd.DataFrame):
    data = daily.sort_values("Date").set_index("Date")
    weekly = pd.DataFrame({
        "Close": data["Close"].resample("W-FRI").last(),
        "High": data["High"].resample("W-FRI").max(),
        "Low": data["Low"].resample("W-FRI").min(),
        "Volume": data["Volume"].resample("W-FRI").sum(min_count=1) if "Volume" in data else np.nan,
    }).dropna(subset=["Close", "High", "Low"])
    if len(weekly) < 34:
        return weekly, pd.Series(dtype="object"), [], None
    # Exclude the still-forming weekly candle using the same 15:45 IST cutoff.
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    friday = now.date() + timedelta(days=(4 - now.weekday()) % 7)
    if len(weekly) and weekly.index[-1].date() == friday and (
        now.date() < friday or (now.date() == friday and now.time() < time(15, 45))
    ):
        weekly = weekly.iloc[:-1]
    close, high, low = weekly["Close"], weekly["High"], weekly["Low"]
    sma = close.rolling(30, min_periods=30).mean()
    prev_close = close.shift(1)
    tr = pd.concat([(high-low), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    # Match TradingView ta.rma(): SMA seed, then Wilder recursive smoothing.
    atr = pd.Series(np.nan, index=tr.index, dtype="float64")
    valid_tr = tr.dropna()
    if len(valid_tr) >= 14:
        seed_pos = tr.index.get_loc(valid_tr.index[13])
        atr.iloc[seed_pos] = float(valid_tr.iloc[:14].mean())
        for pos in range(seed_pos + 1, len(tr)):
            current, previous = tr.iloc[pos], atr.iloc[pos - 1]
            if pd.notna(current) and pd.notna(previous):
                atr.iloc[pos] = previous + (float(current) - previous) / 14.0
    slope = sma - sma.shift(2)
    flat = slope.abs() < atr * 0.05
    stage = pd.Series("Stage 1", index=weekly.index, dtype="object")
    stage.loc[(close > sma) & (slope > 0) & ~flat] = "Stage 2"
    stage.loc[(close < sma) & (slope < 0) & ~flat] = "Stage 4"
    stage.loc[(close > sma) & flat] = "Stage 1"
    other = ~(((close > sma) & (slope > 0) & ~flat) | ((close < sma) & (slope < 0) & ~flat) | ((close > sma) & flat))
    stage.loc[other] = "Stage 3"
    stage.loc[sma.isna() | atr.isna()] = "Unclassified"

    # Exact Pine-port rules used by the live FYERS 450 screener: Stage 2 reset,
    # stage-low invalidation, >=4 weeks (or >=2 weeks with >=90% range),
    # and >=10% advance from the prior breakout price.
    count = 0
    stage2_low = base_low = base_high = last_breakout = np.nan
    base_start = None
    b1_events = []
    for i in range(len(weekly)):
        c, h, l = close.iloc[i], high.iloc[i], low.iloc[i]
        if stage.iloc[i] != "Stage 2" or any(pd.isna(v) for v in (c, h, l)):
            count = 0
            stage2_low = base_low = base_high = last_breakout = np.nan
            base_start = None
            continue
        if count == 0:
            count = 1
            stage2_low, base_low, base_high, last_breakout = l, l, h, h
            base_start = i
            continue
        if l < stage2_low:
            count = 1
            stage2_low, base_low, base_high, last_breakout = l, l, h, h
            base_start = i
            continue
        prior_high = base_high
        base_low, base_high = min(base_low, l), max(base_high, h)
        duration = i - base_start
        range_pct = (base_high - base_low) / base_low * 100 if base_low > 0 else 0
        duration_ok = duration >= 4 or (duration >= 2 and range_pct >= 90)
        advance_ok = pd.notna(last_breakout) and last_breakout > 0 and (c / last_breakout - 1) * 100 >= 10
        if c > prior_high and duration_ok and advance_ok:
            prior_count = count
            count += 1
            if prior_count == 1 and count == 2:
                b1_events.append({
                    "date": weekly.index[i],
                    "price": float(c),
                    "resistance": float(prior_high),
                    "base_weeks": int(duration),
                    "base_range_pct": float(range_pct),
                    "volume_vs_10w": float(weekly["Volume"].iloc[i] / weekly["Volume"].shift(1).rolling(10, min_periods=8).mean().iloc[i])
                        if pd.notna(weekly["Volume"].shift(1).rolling(10, min_periods=8).mean().iloc[i])
                        and weekly["Volume"].shift(1).rolling(10, min_periods=8).mean().iloc[i] > 0 else np.nan,
                })
            base_low, base_high, last_breakout, base_start = l, h, c, i
    return weekly, stage, b1_events, sma


@st.cache_data(ttl=21600, show_spinner=False)
def _official_filings(symbol: str, event_date: str):
    """Retrieve dated NSE filings around the historical B1 event; filing availability varies."""
    try:
        event = pd.Timestamp(event_date).date()
        start, end = event - timedelta(days=180), event + timedelta(days=180)
        session = requests.Session()
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-announcements",
        }
        session.get("https://www.nseindia.com", headers=headers, timeout=8)
        response = session.get(
            "https://www.nseindia.com/api/corporate-announcements",
            params={"index": "equities", "symbol": symbol,
                    "from": start.strftime("%d-%m-%Y"), "to": end.strftime("%d-%m-%Y")},
            headers=headers, timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict):
            payload = payload.get("data", [])
        rows = []
        for item in payload if isinstance(payload, list) else []:
            category = str(item.get("desc") or "").strip()
            subject = str(item.get("subject") or "").strip()
            attachment_text = str(item.get("attchmntText") or "").strip()
            headline = " · ".join(dict.fromkeys(x for x in (subject, attachment_text, category) if x))
            raw_date = str(item.get("an_dt") or item.get("broadcastDateTime") or item.get("dt") or "").strip()
            link = str(item.get("attchmntFile") or item.get("fileName") or "").strip()
            if link.startswith("/"):
                link = "https://www.nseindia.com" + link
            if headline and raw_date:
                parsed = pd.to_datetime(raw_date, errors="coerce", dayfirst=True)
                if pd.notna(parsed):
                    rows.append({"Symbol": symbol, "Filing date": parsed.strftime("%Y-%m-%d"),
                                 "Days from B1": int((parsed.date() - event).days),
                                 "NSE filing": headline, "Official source": link})
        return rows, None
    except Exception as exc:
        return [], f"{symbol}: NSE filing history unavailable ({exc.__class__.__name__})."


def _performance_metrics(daily: pd.DataFrame, event_date: pd.Timestamp, event_price: float, benchmark: pd.DataFrame):
    data = daily[daily["Date"] >= event_date].sort_values("Date").copy()
    if data.empty:
        return {}
    data = data.set_index("Date")
    out = {}
    for weeks in (13, 26, 52, 78):
        target = event_date + pd.Timedelta(weeks=weeks)
        future = data[data.index >= target]
        out[f"{weeks}W return %"] = round((float(future["Close"].iloc[0]) / event_price - 1) * 100, 1) if not future.empty else np.nan
    one_year = data[data.index <= event_date + pd.Timedelta(weeks=52)]
    if not one_year.empty:
        peak_date = one_year["Close"].idxmax()
        peak_price = float(one_year.loc[peak_date, "Close"])
        out["52W peak %"] = round((peak_price / event_price - 1) * 100, 1)
        out["Peak date"] = peak_date.strftime("%Y-%m-%d")
        running_peak = one_year["Close"].cummax()
        drawdown = (one_year["Close"] / running_peak - 1) * 100
        out["Max drawdown from peak %"] = round(float(drawdown.min()), 1)
        out["Worst close vs B1 %"] = round((float(one_year["Close"].min()) / event_price - 1) * 100, 1)
    else:
        out["52W peak %"], out["Peak date"], out["Max drawdown from peak %"], out["Worst close vs B1 %"] = np.nan, "", np.nan, np.nan
    if not benchmark.empty:
        b = benchmark.set_index("Date")["Close"].sort_index()
        b0 = b[b.index >= event_date]
        b1 = b[b.index >= event_date + pd.Timedelta(weeks=52)]
        if not b0.empty and not b1.empty:
            out["NIFTY 500 52W return %"] = round((float(b1.iloc[0]) / float(b0.iloc[0]) - 1) * 100, 1)
            out["Excess vs NIFTY 500 (pp)"] = round(out["52W return %"] - out["NIFTY 500 52W return %"], 1) if pd.notna(out.get("52W return %")) else np.nan
    return out


def _pre_breakout_context(daily: pd.DataFrame, weekly: pd.DataFrame, event_date: pd.Timestamp, event_price: float, benchmark: pd.DataFrame):
    """Capture only information available on or before the B1 week."""
    d = daily.sort_values("Date").copy()
    d = d[d["Date"] <= event_date]
    if d.empty:
        return {}
    close = d.set_index("Date")["Close"].astype(float)
    out = {}
    for weeks in (4, 8, 12):
        prior = close[close.index <= event_date - pd.Timedelta(weeks=weeks)]
        out[f"Prior {weeks}W return %"] = round((event_price / float(prior.iloc[-1]) - 1) * 100, 1) if not prior.empty and prior.iloc[-1] else np.nan
    w = weekly[weekly.index <= event_date].copy()
    if len(w) >= 30:
        wclose = w["Close"]
        ma30 = wclose.rolling(30, min_periods=30).mean()
        out["B1 vs 30W avg %"] = round((event_price / float(ma30.iloc[-1]) - 1) * 100, 1) if pd.notna(ma30.iloc[-1]) and ma30.iloc[-1] else np.nan
        out["30W slope at B1 %"] = round((float(ma30.iloc[-1]) / float(ma30.iloc[-3]) - 1) * 100, 2) if len(ma30) >= 3 and pd.notna(ma30.iloc[-3]) and ma30.iloc[-3] else np.nan
        prior_high_window = wclose.iloc[:-1].tail(52)
        out["Prior 52W high gap %"] = round((event_price / float(prior_high_window.max()) - 1) * 100, 1) if not prior_high_window.empty and prior_high_window.max() else np.nan
    if not benchmark.empty:
        b = benchmark[benchmark["Date"] <= event_date].sort_values("Date").set_index("Date")["Close"]
        for weeks in (13, 26):
            stock_prior = close[close.index <= event_date - pd.Timedelta(weeks=weeks)]
            index_now = b[b.index <= event_date]
            index_prior = b[b.index <= event_date - pd.Timedelta(weeks=weeks)]
            if not stock_prior.empty and not index_now.empty and not index_prior.empty and stock_prior.iloc[-1] and index_prior.iloc[-1]:
                stock_return = (event_price / float(stock_prior.iloc[-1]) - 1) * 100
                index_return = (float(index_now.iloc[-1]) / float(index_prior.iloc[-1]) - 1) * 100
                out[f"Prior {weeks}W excess vs NIFTY 500 (pp)"] = round(stock_return - index_return, 1)
    return out



def _early_accumulation_context(daily, weekly, event_date, benchmark):
    """Find first appearance of candidate accumulation signals in the 12 weeks before B1."""
    w = weekly[weekly.index <= event_date].tail(13).copy()
    if len(w) < 13:
        return {}
    close = w["Close"].astype(float)
    ma30 = weekly["Close"].rolling(30, min_periods=30).mean().reindex(w.index)
    slope = (ma30 / ma30.shift(2) - 1) * 100
    prior_high = weekly["Close"].shift(1).rolling(52, min_periods=26).max().reindex(w.index)
    near_high = ((close / prior_high - 1) * 100 >= -10) & prior_high.notna()
    above_ma = (close > ma30) & ma30.notna()
    positive_slope = (slope > 0) & slope.notna()
    vol5 = weekly["Volume"].rolling(5, min_periods=4).mean().reindex(w.index)
    vol10 = weekly["Volume"].rolling(10, min_periods=8).mean().reindex(w.index)
    volume_tight = (vol5 < vol10) & vol5.notna() & vol10.notna()
    high4 = weekly["High"].rolling(4, min_periods=4).max().reindex(w.index)
    low4 = weekly["Low"].rolling(4, min_periods=4).min().reindex(w.index)
    tight_range = ((high4 / low4 - 1) * 100 <= 15) & low4.gt(0)
    daily_close = daily.sort_values("Date").set_index("Date")["Close"].astype(float)
    index_close = benchmark.sort_values("Date").set_index("Date")["Close"].astype(float) if not benchmark.empty else pd.Series(dtype=float)
    rs = {}
    for date in w.index:
        sn = daily_close[daily_close.index <= date]
        sp = daily_close[daily_close.index <= date - pd.Timedelta(weeks=13)]
        bn = index_close[index_close.index <= date]
        bp = index_close[index_close.index <= date - pd.Timedelta(weeks=13)]
        if not sn.empty and not sp.empty and not bn.empty and not bp.empty and sp.iloc[-1] and bp.iloc[-1]:
            rs[date] = (float(sn.iloc[-1]) / float(sp.iloc[-1]) - 1) * 100 - (float(bn.iloc[-1]) / float(bp.iloc[-1]) - 1) * 100
    rs_series = pd.Series(rs).reindex(w.index)
    conditions = {"RS excess >20pp": rs_series >= 20, "Price above 30W SMA": above_ma, "30W SMA slope positive": positive_slope, "Within 10% of prior 52W high": near_high, "5W volume below 10W average": volume_tight, "4W range <=15%": tight_range}
    out = {}
    for label, condition in conditions.items():
        dates = condition.fillna(False)
        dates = dates[dates].index
        first = dates[0] if len(dates) else pd.NaT
        out[f"First {label} date"] = first.strftime("%Y-%m-%d") if pd.notna(first) else "Not observed"
        out[f"Weeks before B1 · {label}"] = int(round((event_date - first).days / 7)) if pd.notna(first) else np.nan
    return out

def _sector_strength_at_event(prices: pd.DataFrame, sector_map: dict, sector: str, event_date: pd.Timestamp, benchmark: pd.DataFrame):
    """Cross-sectional sector median returns, using only closes available by the event date."""
    sector_returns = {13: [], 26: []}
    for symbol, member_sector in sector_map.items():
        if member_sector != sector:
            continue
        frame = prices[prices["Ticker"] == f"{symbol}.NS"]
        if frame.empty:
            continue
        series = frame[frame["Date"] <= event_date].sort_values("Date").set_index("Date")["Close"]
        if series.empty:
            continue
        for weeks in (13, 26):
            prior = series[series.index <= event_date - pd.Timedelta(weeks=weeks)]
            if not prior.empty and prior.iloc[-1]:
                sector_returns[weeks].append((float(series.iloc[-1]) / float(prior.iloc[-1]) - 1) * 100)
    b = benchmark[benchmark["Date"] <= event_date].sort_values("Date").set_index("Date")["Close"] if not benchmark.empty else pd.Series(dtype=float)
    result = {}
    for weeks in (13, 26):
        if sector_returns[weeks]:
            median_return = float(np.median(sector_returns[weeks]))
            result[f"Sector median prior {weeks}W return %"] = round(median_return, 1)
            prior_b = b[b.index <= event_date - pd.Timedelta(weeks=weeks)]
            if not b.empty and not prior_b.empty and prior_b.iloc[-1]:
                benchmark_return = (float(b.iloc[-1]) / float(prior_b.iloc[-1]) - 1) * 100
                result[f"Sector excess vs NIFTY 500 {weeks}W (pp)"] = round(median_return - benchmark_return, 1)
    return result


def _winner_setup_score(row: dict) -> int:
    """Exploratory 0-100 B1 setup score; points are not calibrated probabilities."""
    def number(key):
        try:
            value = float(row.get(key, np.nan))
            return value if np.isfinite(value) else np.nan
        except (TypeError, ValueError):
            return np.nan
    score = 0.0
    value = number("Prior 12W return %")
    if pd.notna(value): score += 20 * np.clip(value / 50.0, 0, 1)
    value = number("Prior 13W excess vs NIFTY 500 (pp)")
    if pd.notna(value): score += 25 * np.clip(value / 40.0, 0, 1)
    value = number("B1 vs 30W avg %")
    if pd.notna(value): score += 15 * np.clip(value / 40.0, 0, 1)
    value = number("30W slope at B1 %")
    if pd.notna(value): score += 15 * np.clip(value / 3.0, 0, 1)
    value = number("Prior 52W high gap %")
    if pd.notna(value): score += 15 * np.clip((value + 20.0) / 20.0, 0, 1)
    value = number("Base duration (weeks)")
    if pd.notna(value): score += 10 * np.clip(min(value / 4.0, (16.0 - value) / 8.0), 0, 1)
    return int(round(score))

def run_historical_breakout_postmortem():
    # Winners are selected by subsequent historical performance, then traced backwards to B1.
    try:
        from fyers_relative_strength_weinstein import _fyers_universe
        universe = _fyers_universe()[["Symbol", "Company", "Sector"]].drop_duplicates("Symbol")
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(), f"Could not load current FYERS 450 master stocks ({exc.__class__.__name__}).", pd.DataFrame()
    symbols = tuple(universe["Symbol"].astype(str).str.strip().tolist())
    prices = _history_5y(symbols)
    if prices.empty:
        return pd.DataFrame(), pd.DataFrame(), "Yahoo Finance returned no 5-year price history.", pd.DataFrame()
    benchmark = prices[prices["Ticker"] == "^CRSLDX"].copy()
    company_map = dict(zip(universe["Symbol"], universe["Company"]))
    sector_map = dict(zip(universe["Symbol"], universe["Sector"]))
    qualifying = []
    failed_candidates = []
    for symbol in symbols:
        daily = prices[prices["Ticker"] == f"{symbol}.NS"].copy()
        if daily.empty:
            continue
        weekly, stages, events, _ = _weekly_stage_and_b1(daily)
        if weekly.empty or stages.empty or not events:
            continue
        # Evaluate every valid B1 using only prices after that event. Require >=100%
        # in at least one 26-, 52- or 78-week horizon.
        for event in events:
            event_date = pd.Timestamp(event["date"])
            metrics = _performance_metrics(daily, event_date, event["price"], benchmark)
            horizons = [(h, metrics.get(f"{h}W return %", np.nan)) for h in (26, 52, 78)]
            valid = [(h, value) for h, value in horizons if pd.notna(value) and value >= 100.0]
            if not valid:
                observed = metrics.get("52W return %", np.nan)
                if pd.notna(observed) and observed < 30:
                    failed_candidates.append((symbol, event_date, event, observed))
                continue
            best_horizon, best_return = max(valid, key=lambda item: item[1])
            pre = _pre_breakout_context(daily, weekly, event_date, event["price"], benchmark)
            row = {
                "Symbol": symbol,
                "Company": company_map.get(symbol, symbol),
                "Sector": sector_map.get(symbol, "Unknown"),
                "B1 date": event_date.strftime("%Y-%m-%d"),
                "B1 close": round(event["price"], 2),
                "Prior base resistance": round(event["resistance"], 2),
                "Base duration (weeks)": event["base_weeks"],
                "Base range %": round(event["base_range_pct"], 1),
                "Breakout volume / 10W avg": round(event["volume_vs_10w"], 2) if pd.notna(event["volume_vs_10w"]) else np.nan,
                "Best forward horizon (weeks)": best_horizon,
                "Best forward return %": round(best_return, 1),
            }
            row.update(pre)
            row.update(metrics)
            row["Winner setup score / 100"] = _winner_setup_score(row)
            qualifying.append((symbol, event_date, row))
    if not qualifying:
        return pd.DataFrame(), pd.DataFrame(), "No B1 events followed by a 100% gain within 26, 52 or 78 weeks were found in the available five-year sample.", pd.DataFrame()
    # Keep the earliest qualifying B1 per stock: this is the earliest qualifying setup
    # identified by the rule, not necessarily the stock's first-ever breakout.
    earliest_by_symbol = {}
    for item in sorted(qualifying, key=lambda x: x[1]):
        earliest_by_symbol.setdefault(item[0], item)
    winners = sorted(earliest_by_symbol.values(), key=lambda x: x[2]["Best forward return %"], reverse=True)[:20]
    # Expensive enrichment is performed only for the final 20 winners, not every qualifying B1.
    enriched_rows = []
    for symbol, event_date, row in winners:
        daily = prices[prices["Ticker"] == f"{symbol}.NS"].copy()
        weekly, _, _, _ = _weekly_stage_and_b1(daily)
        row.update(_early_accumulation_context(daily, weekly, event_date, benchmark))
        row.update(_sector_strength_at_event(prices, sector_map, sector_map.get(symbol, "Unknown"), event_date, benchmark))
        enriched_rows.append(row)
    summary = pd.DataFrame(enriched_rows).reset_index(drop=True)
    failed_by_symbol = {}
    for item in sorted(failed_candidates, key=lambda x: x[1], reverse=True):
        failed_by_symbol.setdefault(item[0], item)
    failed_rows = []
    for symbol, event_date, event, observed in list(failed_by_symbol.values())[:20]:
        daily = prices[prices["Ticker"] == f"{symbol}.NS"].copy()
        weekly, _, _, _ = _weekly_stage_and_b1(daily)
        row = {"Symbol": symbol, "B1 date": pd.Timestamp(event_date).strftime("%Y-%m-%d"), "52W return %": round(float(observed), 1), "Base duration (weeks)": event["base_weeks"], "Base range %": round(event["base_range_pct"], 1), "Breakout volume / 10W avg": round(event["volume_vs_10w"], 2) if pd.notna(event["volume_vs_10w"]) else np.nan}
        row.update(_pre_breakout_context(daily, weekly, event_date, event["price"], benchmark))
        row.update(_early_accumulation_context(daily, weekly, event_date, benchmark))
        row["Winner setup score / 100"] = _winner_setup_score(row)
        failed_rows.append(row)
    failures = pd.DataFrame(failed_rows)
    # Historical NSE filing requests are network-heavy; load them separately on demand.
    filing_df = pd.DataFrame()
    note = (
        f"Explosive winners cohort: {len(summary)} stocks with at least +100% subsequent return "
        "within 26, 52 or 78 weeks after a valid B1. Earliest qualifying B1 per stock is shown. "
        "Universe is today's FYERS 450 master stocks, not point-in-time historical constituents; "
        "the five-year sample can miss older B1 events. Winner selection uses future returns by design."
    )
    return summary, filing_df, note, failures


def render_historical_breakout_postmortem():
    st.subheader("Historical Explosive Winners · FYERS 450")
    st.caption("Finds FYERS 450 stocks that gained at least 100% within 26, 52 or 78 weeks after a historical B1, then studies the earliest qualifying B1 and the 4–12 weeks before it.")
    st.info("This is a hindsight-selected winners study for discovering pre-breakout patterns, not a validated trading strategy. A dated filing near B1 is evidence to investigate, not proof of causation.")
    if st.button("Run / refresh Explosive Winners study", key="run_six_stock_postmortem"):
        # Explicit refresh invalidates the five-year price batches and filing lookups.
        _history_batch.clear()
        _official_filings.clear()
        with st.spinner("Scanning five years for historical 100%+ winners, tracing B1 dates and checking NSE filings…"):
            result = run_historical_breakout_postmortem()
        st.session_state["six_stock_postmortem_data"] = result
        st.session_state["six_stock_postmortem_version"] = "nifty500-winner-failure-v8"
    if st.session_state.get("six_stock_postmortem_version") == "nifty500-winner-failure-v8":
        summary, filings, warning, failures = st.session_state.get("six_stock_postmortem_data", (pd.DataFrame(), pd.DataFrame(), "", pd.DataFrame()))
        if warning:
            st.warning(warning)
        if not summary.empty:
            winner_tab, signature_tab, accumulation_tab, comparison_tab = st.tabs(["Explosive Winners", "Pre-Breakout Signature Analysis", "Early Accumulation Detection", "Winner vs Failed B1"])
            with winner_tab:
                st.caption("Winner setup score is an exploratory 0–100 ranking of the B1 conditions; it is not a probability or a live buy signal.")
                st.dataframe(summary, use_container_width=True, hide_index=True)
                st.download_button("Download explosive winners study (CSV)", summary.to_csv(index=False).encode("utf-8"),
                                   "fyers450_explosive_winners_b1_study.csv", "text/csv", key="download_six_stock_postmortem")
            with signature_tab:
                st.markdown("**What was happening before the first qualifying B1?**")
                st.caption("All pre-breakout measurements use price data available on or before the B1 week. Sector strength is the median return of current FYERS 450 master stocks classified in that sector; it is a research proxy, not a historical point-in-time sector index.")
                signature_cols = [
                    "Symbol", "Company", "Sector", "B1 date",
                    "Prior 4W return %", "Prior 8W return %", "Prior 12W return %",
                    "Prior 13W excess vs NIFTY 500 (pp)", "Prior 26W excess vs NIFTY 500 (pp)",
                    "Sector median prior 13W return %", "Sector excess vs NIFTY 500 13W (pp)",
                    "Sector median prior 26W return %", "Sector excess vs NIFTY 500 26W (pp)",
                    "B1 vs 30W avg %", "30W slope at B1 %", "Prior 52W high gap %",
                    "Base duration (weeks)", "Base range %", "Breakout volume / 10W avg",
                ]
                available_cols = [col for col in signature_cols if col in summary.columns]
                st.dataframe(summary[available_cols], use_container_width=True, hide_index=True)
                st.download_button("Download pre-breakout signature (CSV)", summary[available_cols].to_csv(index=False).encode("utf-8"),
                                   "fyers450_pre_breakout_signature.csv", "text/csv", key="download_pre_breakout_signature")
            with accumulation_tab:
                st.markdown("**When did early accumulation clues first appear?**")
                st.caption("Signals are measured over the 12 completed weeks before B1. These are exploratory historical clues, not entry triggers.")
                early_cols = ["Symbol", "Company", "Sector", "B1 date"]
                for label in ["RS excess >20pp", "Price above 30W SMA", "30W SMA slope positive", "Within 10% of prior 52W high", "5W volume below 10W average", "4W range <=15%"]:
                    early_cols.extend([f"First {label} date", f"Weeks before B1 · {label}"])
                early_available = [col for col in early_cols if col in summary.columns]
                st.dataframe(summary[early_available], use_container_width=True, hide_index=True)
                st.download_button("Download early accumulation timeline (CSV)", summary[early_available].to_csv(index=False).encode("utf-8"),
                                   "fyers450_early_accumulation_timeline.csv", "text/csv", key="download_early_accumulation")
            with comparison_tab:
                st.markdown("**Winner setup score · Winner vs failed B1**")
                st.caption("The 0–100 setup score weights pre-B1 momentum (20), relative strength (25), price vs 30W average (15), 30W slope (15), proximity to prior 52W high (15), and base duration (10). It is an exploratory ranking score, NOT a calibrated probability. Winners: +100% in 26/52/78 weeks. Failed/weak: full 52-week observation and return below +30%. Retrospective cohorts, not a validated prediction test.")
                if not failures.empty:
                    wv = summary.copy(); wv["Cohort"] = "Explosive winners"
                    fv = failures.copy(); fv["Cohort"] = "Failed / weak B1"
                    cols = [x for x in ["Cohort","Symbol","B1 date","Prior 4W return %","Prior 8W return %","Prior 12W return %","Prior 13W excess vs NIFTY 500 (pp)","B1 vs 30W avg %","30W slope at B1 %","Prior 52W high gap %","Base duration (weeks)","Base range %","Breakout volume / 10W avg","Winner setup score / 100"] if x in wv.columns and x in fv.columns]
                    combined = pd.concat([wv[cols], fv[cols]], ignore_index=True)
                    st.dataframe(combined, use_container_width=True, hide_index=True)
                    st.download_button("Download winner vs failed B1 comparison (CSV)", combined.to_csv(index=False).encode("utf-8"), "fyers450_winner_vs_failed_b1.csv", "text/csv", key="download_winner_failure_comparison")
                    metrics_cols = [x for x in cols if x not in ["Cohort","Symbol","B1 date"]]
                    st.dataframe(combined.groupby("Cohort")[metrics_cols].median().round(1), use_container_width=True)
                    score_gap = combined.groupby("Cohort")["Winner setup score / 100"].median() if "Winner setup score / 100" in combined else pd.Series(dtype=float)
                    if len(score_gap) == 2:
                        st.metric("Median setup-score gap · winners minus weak B1", f"{score_gap.get('Explosive winners', 0) - score_gap.get('Failed / weak B1', 0):.1f} points")
                else:
                    st.warning("No qualifying failed B1 cohort was available in this five-year sample.")
        if not filings.empty:
            st.markdown("**Official NSE filings within ±180 days of each first B1**")
            st.dataframe(filings, use_container_width=True, hide_index=True,
                         column_config={"Official source": st.column_config.LinkColumn("Official source")})
            st.download_button("Download winner NSE filings (CSV)", filings.to_csv(index=False).encode("utf-8"),
                               "fyers450_b1_nse_filings.csv", "text/csv", key="download_six_stock_filings")
        elif not summary.empty:
            st.caption("Official NSE filing lookups are deferred so the price-history and pre-breakout analysis can finish quickly. The price study is complete; filings can be checked separately if needed.")
    else:
        st.caption("Run this separately from the live FYERS 450 screener. It does not change any live scanner filters, scores or watchlists.")
