from __future__ import annotations

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from canonical_microsector import load_canonical_microsectors


OFFICIAL_SECTOR_INDEX_FILES = {
    "Auto": "ind_niftyautolist.csv", "Bank": "ind_niftybanklist.csv",
    "Chemicals": "ind_niftyChemicals_list.csv", "Financial Services": "ind_niftyfinancelist.csv",
    "FMCG": "ind_niftyfmcglist.csv", "Healthcare": "ind_niftyhealthcarelist.csv",
    "IT": "ind_niftyitlist.csv", "Media": "ind_niftymedialist.csv",
    "Metal": "ind_niftymetallist.csv", "Pharma": "ind_niftypharmalist.csv",
    "Private Bank": "ind_nifty_privatebanklist.csv", "PSU Bank": "ind_niftypsubanklist.csv",
    "Realty": "ind_niftyrealtylist.csv", "Consumer Durables": "ind_niftyconsumerdurableslist.csv",
    "Oil & Gas": "ind_niftyoilgaslist.csv", "Power": "ind_niftypowerlist.csv",
    "Capital Goods": "ind_niftycapitalgoodslist.csv", "Cement": "ind_niftycementlist.csv",
    "Construction": "ind_niftyconstructionlist.csv", "Telecommunications": "ind_niftytelecomlist.csv",
    "Nifty500 Healthcare": "ind_nifty500Healthcare_list.csv",
    "MidSmall Financial Services": "ind_niftymidsmallfinancailservice_list.csv",
    "MidSmall Healthcare": "ind_niftymidsmallhealthcare_list.csv",
    "MidSmall IT & Telecom": "ind_niftymidsmallitAndtelecom_list.csv",
}


def _read_official_constituent_csv(content):
    """Parse Nifty constituent CSVs despite BOMs, encoding and delimiter variations."""
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            frame = pd.read_csv(pd.io.common.BytesIO(content), encoding=encoding, sep=None, engine="python")
            frame.columns = [str(c).replace("\\ufeff", "").strip() for c in frame.columns]
            symbol_col = next((c for c in frame.columns if c.strip().lower() in {"symbol", "ticker"}), None)
            if symbol_col:
                return frame, symbol_col
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Could not parse a recognised Symbol column ({type(last_error).__name__ if last_error else 'unknown'})")


@st.cache_data(ttl=86400, show_spinner=False)
def _official_sector_universe():
    baskets, errors = {}, []
    base = "https://www.niftyindices.com/IndexConstituent/"
    for sector, filename in OFFICIAL_SECTOR_INDEX_FILES.items():
        try:
            response = requests.get(base + filename,
                headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*", "Referer": "https://www.niftyindices.com/"},
                timeout=15)
            response.raise_for_status()
            frame, col = _read_official_constituent_csv(response.content)
            values = sorted({str(v).strip().upper() + ".NS" for v in frame[col].dropna()
                             if str(v).strip() and str(v).strip().lower() != "nan"})
            if values:
                baskets["Nifty " + sector] = values
            else:
                errors.append(sector + ": parsed file but no symbols were found")
        except Exception as exc:
            errors.append(sector + ": " + str(exc)[:120])
    return baskets, errors

@st.cache_data(ttl=900, show_spinner=False)
def _fyers_daily_history(app_id, access_token, fyers_symbol, days=1900):
    """Fetch long daily history in bounded chunks to avoid oversized FYERS requests."""
    end_date = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    start_date = end_date - timedelta(days=days)
    cursor = start_date
    frames = []
    chunk_days = 330
    while cursor <= end_date:
        chunk_end = min(cursor + timedelta(days=chunk_days), end_date)
        try:
            response = requests.get(
                "https://api-t1.fyers.in/data/history",
                params={"symbol": fyers_symbol, "resolution": "D", "date_format": "1",
                        "range_from": str(cursor), "range_to": str(chunk_end), "cont_flag": "1"},
                headers={"Authorization": f"{app_id}:{access_token}"},
                timeout=20,
            )
            payload = response.json()
            if response.ok and payload.get("s") == "ok":
                candles = payload.get("candles") or []
                if candles:
                    frame = pd.DataFrame(candles, columns=["Epoch", "Open", "High", "Low", "Close", "Volume"][:len(candles[0])])
                    frame["Date"] = pd.to_datetime(frame["Epoch"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
                    frames.append(frame.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]]
                                  .apply(pd.to_numeric, errors="coerce").dropna(subset=["Close"]))
        except Exception:
            pass
        cursor = chunk_end + timedelta(days=1)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames).sort_index().loc[lambda x: ~x.index.duplicated(keep="last")]


def _build_price_matrix(symbols, fyers_session):
    symbols=tuple(sorted(set(symbols)))
    prices={}
    failed=list(symbols)
    if fyers_session and fyers_session[0] and fyers_session[1]:
        app_id,token=fyers_session
        failed=[]
        with ThreadPoolExecutor(max_workers=5) as pool:
            jobs={pool.submit(_fyers_daily_history,app_id,token,"NSE:"+sym.removesuffix(".NS")+"-EQ"):sym for sym in symbols}
            for job in as_completed(jobs):
                sym=jobs[job]
                try:
                    frame=job.result()
                    if len(frame)>=210: prices[sym]=frame
                    else: failed.append(sym)
                except Exception: failed.append(sym)
    if failed:
        raw=_download_daily(tuple(failed))
        for sym in failed:
            close=_series(raw,sym,"Close")
            if close.empty: continue
            part=pd.DataFrame({"Close":close})
            for field in ("Open", "High", "Low", "Volume"):
                part[field]=_series(raw,sym,field).reindex(part.index)
            prices[sym]=part
    return prices, len(symbols)-len(failed), len(failed)


def _normalise_nse_symbol(value):
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE"}:
        return None
    if text.startswith("NSE:"):
        text = text[4:]
    text = text.replace("-EQ", "").replace(".NS", "").strip()
    if not text or any(ch.isspace() for ch in text):
        return None
    return text + ".NS"


@st.cache_data(ttl=900, show_spinner=False)
def _fo_symbols():
    """Read NSE permitted-lot CSV; SYMBOL is the tradable ticker, not UNDERLYING."""
    url = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "text/csv,application/octet-stream,text/plain,*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/products-services/equity-derivatives-contract-information",
        "Origin": "https://www.nseindia.com",
    }
    session = requests.Session()
    session.headers.update(headers)
    try:
        for landing in ("https://www.nseindia.com/",
                        "https://www.nseindia.com/products-services/equity-derivatives-contract-information"):
            try:
                session.get(landing, timeout=12)
            except Exception:
                pass
        response = session.get(url, timeout=25)
        response.raise_for_status()
        content = response.content
        content_type = response.headers.get("Content-Type", "unknown")
        if len(content) < 500 or b"<html" in content[:500].lower():
            return set(), (f"NSE permitted-lot download did not return a CSV "
                           f"({len(content)} bytes; {content_type}).")
        best, best_column = set(), None
        # NSE's permitted-lot report contains two preamble/header rows.
        # Skip both, then explicitly prefer SYMBOL over UNDERLYING (company name).
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            for skip in (2, 0, 1, 3):
                try:
                    frame = pd.read_csv(pd.io.common.BytesIO(content), encoding=encoding,
                                        skiprows=skip, dtype=str)
                    frame.columns = [str(c).replace("\\ufeff", "").strip().upper() for c in frame.columns]
                    col = "SYMBOL" if "SYMBOL" in frame.columns else next(
                        (c for c in frame.columns if c in {"UNDERLYING_SYMBOL", "UNDERLYING SYMBOL"}), None)
                    if col:
                        values = {_normalise_nse_symbol(x) for x in frame[col].dropna()}
                        values.discard(None)
                        if len(values) > len(best):
                            best, best_column = values, col
                except Exception:
                    continue
        if len(best) < 50:
            return set(), (f"NSE permitted-lot CSV downloaded ({len(content)} bytes; {content_type}), "
                           f"but column {best_column or 'SYMBOL'} yielded only {len(best)} valid symbols. "
                           "Incomplete F&O universe withheld.")
        return best, None
    except Exception as exc:
        return set(), f"NSE F&O universe request failed ({type(exc).__name__}: {str(exc)[:120]})."

@st.cache_data(ttl=900, show_spinner=False)
def _download_daily(symbols):
    symbols = tuple(sorted(set(symbols)))
    if not symbols:
        return pd.DataFrame()
    try:
        return yf.download(list(symbols), period="5y", interval="1d", group_by="ticker",
                           auto_adjust=True, progress=False, threads=False)
    except Exception:
        return pd.DataFrame()


def _series(raw, symbol, field):
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            if (symbol, field) in raw.columns:
                out = raw[(symbol, field)]
            elif (field, symbol) in raw.columns:
                out = raw[(field, symbol)]
            else:
                return pd.Series(dtype=float)
        else:
            if field not in raw.columns:
                return pd.Series(dtype=float)
            out = raw[field]
        return pd.to_numeric(out, errors="coerce").dropna().sort_index()
    except Exception:
        return pd.Series(dtype=float)


def _metrics(close, volume):
    close = pd.to_numeric(close, errors="coerce").dropna().sort_index()
    if len(close) < 210:
        return None
    daily200 = close.ewm(span=200, adjust=False, min_periods=200).mean()
    weekly = close.resample("W-FRI").last().dropna()
    weekly200 = weekly.ewm(span=200, adjust=False, min_periods=200).mean()
    last, prev = float(close.iloc[-1]), float(close.iloc[-2])
    d200, p200 = float(daily200.iloc[-1]), float(daily200.iloc[-2])
    w200 = float(weekly200.iloc[-1]) if len(weekly200) and pd.notna(weekly200.iloc[-1]) else np.nan
    ret = lambda n: (last / float(close.iloc[-n-1]) - 1) * 100 if len(close) > n and close.iloc[-n-1] else np.nan
    vol_avg = volume.shift(1).rolling(20, min_periods=20).mean().iloc[-1] if len(volume) else np.nan
    vol_ratio = float(volume.iloc[-1] / vol_avg) if len(volume) and pd.notna(vol_avg) and vol_avg > 0 else np.nan
    below_d = last < d200
    below_w = pd.notna(w200) and last < w200
    cross = prev >= p200 and last < d200
    prior20_low = float(close.iloc[-21:-1].min()) if len(close) >= 21 else np.nan
    breakdown = last < prior20_low if pd.notna(prior20_low) else False
    return {"Price":last, "1W %":ret(5), "1M %":ret(21), "3M %":ret(63),
            "Daily 200 EMA gap %":(last/d200-1)*100, "Weekly 200 EMA gap %":(last/w200-1)*100 if pd.notna(w200) and w200 else np.nan,
            "Below Daily 200 EMA":below_d, "Below Weekly 200 EMA":below_w,
            "Fresh bearish 200 EMA cross":cross, "20D low breakdown":breakdown,
            "Volume / 20D avg":vol_ratio, "Data date":close.index[-1].strftime("%d %b %Y")}



def _style_signed_columns(frame, columns):
    """Red for negative performance, green for positive performance."""
    def shade(value):
        if pd.isna(value): return ""
        if value < 0: return "background-color: #5b2525; color: #ffdada;"
        if value > 0: return "background-color: #174b36; color: #d8ffea;"
        return ""
    valid = [col for col in columns if col in frame.columns]
    return frame.style.applymap(shade, subset=valid)


def _style_sector_table(frame):
    styled = _style_signed_columns(frame, [
        "Average 1W %", "Average 1M %", "Average 3M %",
        "1M RS vs NIFTY (pp)", "3M RS vs NIFTY (pp)", "1M RS vs NIFTY 500 (pp)"
    ])
    # Avoid Styler.background_gradient: it imports matplotlib, which is not
    # guaranteed in the Streamlit runtime. Use lightweight cell CSS instead.
    for col, color in (("Weakness score", "#662b2b"), ("Below Daily 200 EMA %", "#75451f"),
                       ("Below Weekly 200 EMA %", "#75451f")):
        if col in frame.columns:
            styled = styled.applymap(
                lambda value, c=color: f"background-color: {c}; color: #fff0e6; font-weight: bold;" if pd.notna(value) else "",
                subset=[col]
            )
    return styled


def _style_stock_table(frame):
    styled = _style_signed_columns(frame, [
        "1W %", "1M %", "3M %", "1M RS vs NIFTY (pp)",
        "1M RS vs NIFTY 500 (pp)", "1M RS vs sector basket (pp)",
        "3M RS vs NIFTY 500 (pp)", "Daily 200 EMA gap %", "Weekly 200 EMA gap %"
    ])
    if "Classification" in frame.columns:
        def classification_row(row):
            label = str(row.get("Classification", ""))
            if label.startswith("A"):
                color = "background-color: #662b2b; color: #ffe1e1;"
            elif label.startswith("C"):
                color = "background-color: #664b1f; color: #fff0c2;"
            else:
                color = ""
            return [color] * len(row)
        styled = styled.apply(classification_row, axis=1)
    if "Sector weak" in frame.columns:
        styled = styled.applymap(
            lambda value: "background-color: #662b2b; color: #ffe1e1; font-weight: bold;" if value is True else "",
            subset=["Sector weak"]
        )
    return styled


def _build_microsector_weakness(price_map, micro_sectors, nifty500):
    """Use canonical F&O microsector baskets and NIFTY 500 benchmark-relative zones."""
    membership = {}
    rows = []
    bench = pd.to_numeric(nifty500, errors="coerce").dropna().sort_index()
    bench1 = (float(bench.iloc[-1]) / float(bench.iloc[-22]) - 1) * 100 if len(bench) >= 22 else np.nan
    bench3 = (float(bench.iloc[-1]) / float(bench.iloc[-64]) - 1) * 100 if len(bench) >= 64 else np.nan
    for name, definition in (micro_sectors or {}).items():
        try:
            group, symbols = definition
        except Exception:
            continue
        valid_returns = []
        for symbol in symbols:
            membership.setdefault(symbol, []).append(name)
            frame = price_map.get(symbol, pd.DataFrame())
            close = pd.to_numeric(frame.get("Close", pd.Series(dtype=float)), errors="coerce").dropna().sort_index()
            if len(close) >= 64:
                valid_returns.append(((float(close.iloc[-1]) / float(close.iloc[-22]) - 1) * 100,
                                      (float(close.iloc[-1]) / float(close.iloc[-64]) - 1) * 100))
        minimum = max(2, int(np.ceil(len(symbols) * 0.5)))
        if len(valid_returns) < minimum or pd.isna(bench1) or pd.isna(bench3):
            rows.append({"Microsector": name, "Parent group": group, "Stocks available": len(valid_returns),
                         "Stocks listed": len(symbols), "1M return %": np.nan, "3M return %": np.nan,
                         "1M RS vs NIFTY 500 (pp)": np.nan, "3M RS vs NIFTY 500 (pp)": np.nan,
                         "Zone": "Insufficient data", "Microsector weak": False})
            continue
        avg1 = float(np.mean([x[0] for x in valid_returns]))
        avg3 = float(np.mean([x[1] for x in valid_returns]))
        rs1, rs3 = avg1 - bench1, avg3 - bench3
        zone = "Leading" if rs3 >= 0 and rs1 >= 0 else "Weakening" if rs3 >= 0 else "Improving" if rs1 >= 0 else "Lagging"
        rows.append({"Microsector": name, "Parent group": group, "Stocks available": len(valid_returns),
                     "Stocks listed": len(symbols), "1M return %": avg1, "3M return %": avg3,
                     "1M RS vs NIFTY 500 (pp)": rs1, "3M RS vs NIFTY 500 (pp)": rs3,
                     "Zone": zone, "Microsector weak": zone in {"Weakening", "Lagging"}})
    return pd.DataFrame(rows), membership


def _early_weakness_signal(frame):
    """Replicate the supplied daily Chartink-style early-weakness conditions."""
    if frame is None or frame.empty:
        return {"Early weakness technical setup": False}
    data = frame.copy()
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in data.columns for col in required):
        return {"Early weakness technical setup": False}
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=required).sort_index()
    if len(data) < 60:
        return {"Early weakness technical setup": False}
    o, h, low, c, v = (data[x] for x in required)
    ema20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    sma14v = v.rolling(14, min_periods=14).mean()
    sma20v = v.rolling(20, min_periods=20).mean()
    sma14c = c.rolling(14, min_periods=14).mean()
    sma50c = c.rolling(50, min_periods=50).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(loss.ne(0), 100)

    lowest5 = low.rolling(5, min_periods=5).min()
    highest5 = h.rolling(5, min_periods=5).max()
    fast_k = 100 * (c - lowest5) / (highest5 - lowest5).replace(0, np.nan)
    slow_k = fast_k.rolling(3, min_periods=3).mean()
    slow_d = slow_k.rolling(3, min_periods=3).mean()

    previous_close = c.shift(1)
    true_range = pd.concat([(h-low), (h-previous_close).abs(), (low-previous_close).abs()], axis=1).max(axis=1)
    up_move = h.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr = true_range.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr.replace(0, np.nan)

    i = len(data) - 1
    prior10_low = low.shift(1).rolling(10, min_periods=10).min()
    checks = {
        "14D avg volume >= 100,000": sma14v.iloc[i] >= 100000,
        "14D avg close >= ₹25": sma14c.iloc[i] >= 25,
        "Previous close above EMA20": c.iloc[i-1] > ema20.iloc[i-1],
        "Close below EMA20": c.iloc[i] < ema20.iloc[i],
        "Close below previous 10D low": c.iloc[i] < prior10_low.iloc[i],
        "Volume > 1.5x 20D average": v.iloc[i] > 1.5 * sma20v.iloc[i],
        "Open equals high": np.isclose(o.iloc[i], h.iloc[i], rtol=0, atol=0.000001),
        "Close in bottom 25% of range": (c.iloc[i] - low.iloc[i]) <= 0.25 * (h.iloc[i] - low.iloc[i]),
        "RSI crossed below 50": rsi.iloc[i-1] >= 50 and rsi.iloc[i] < 50,
        "Slow stochastic K crossed below D": slow_k.iloc[i-1] >= slow_d.iloc[i-1] and slow_k.iloc[i] < slow_d.iloc[i],
        "Slow stochastic K > 40": slow_k.iloc[i] > 40,
        "Slow stochastic D > 40": slow_d.iloc[i] > 40,
        "Close below SMA50": c.iloc[i] < sma50c.iloc[i],
        "-DI above +DI": minus_di.iloc[i] > plus_di.iloc[i],
        "Close >= 93% of EMA20": c.iloc[i] >= 0.93 * ema20.iloc[i],
        "Close >= 90% of close 5 sessions ago": c.iloc[i] >= 0.90 * c.iloc[i-5],
    }
    valid = all(pd.notna(value) and bool(value) for value in checks.values())
    return {
        "Early weakness technical setup": bool(valid),
        "Early weakness conditions passed": int(sum(pd.notna(x) and bool(x) for x in checks.values())),
        "Early weakness conditions total": len(checks),
        "Early weakness RSI": float(rsi.iloc[i]) if pd.notna(rsi.iloc[i]) else np.nan,
        "Early weakness EMA20": float(ema20.iloc[i]) if pd.notna(ema20.iloc[i]) else np.nan,
        "Early weakness volume / 20D avg": float(v.iloc[i] / sma20v.iloc[i]) if pd.notna(sma20v.iloc[i]) and sma20v.iloc[i] > 0 else np.nan,
        "Early weakness data date": data.index[-1].strftime("%d %b %Y"),
    }

def render_weakness_breakdown_radar(sector_stocks, sector_tickers, fyers_session=None, micro_sectors=None):
    st.markdown("## 📉 Weakness & Breakdown Radar")
    st.caption("Independent bearish research page · sector and microsector membership comes exclusively from the uploaded 221-stock F&O master. NIFTY 500 is retained only as a broad-market benchmark.")
    # The canonical F&O master is the complete stock universe for this page.
    canonical_baskets, canonical_metadata, canonical_rows = load_canonical_microsectors()
    sector_members = {}
    canonical_micro_sectors = {}
    for microsector, (parent_sector, tickers) in canonical_baskets.items():
        canonical_micro_sectors[microsector] = (parent_sector, tuple(tickers))
        sector_members.setdefault(parent_sector, set()).update(tickers)
    sector_map = {sector: tuple(sorted(tickers)) for sector, tickers in sector_members.items()}
    sector_membership = {}
    for sector, basket in sector_map.items():
        for symbol in basket:
            sector_membership.setdefault(symbol, []).append(sector)
    sector_symbols = set(sector_membership)
    # Every member of this master is in-scope; do not re-filter against a live NSE file.
    fo = set(sector_symbols)
    fo_error = None
    micro_sectors = canonical_micro_sectors
    all_symbols = sorted(sector_symbols)
    with st.expander("Universe & data status", expanded=False):
        st.write(f"Canonical F&O master: {canonical_metadata.get('master_stocks', 0)} stocks · {canonical_metadata.get('sectors', 0)} sectors · {canonical_metadata.get('canonical_microsectors', 0)} microsectors.")
        st.write(f"Unique canonical constituents: {len(all_symbols)} across {len(sector_map)} parent sectors.")
        st.write(f"F&O stocks in canonical master: {len(fo)}.")
        st.write(f"Canonical F&O stocks mapped to sector baskets: {len(set(all_symbols) & fo)}.")
        st.write("FYERS session: connected" if fyers_session and fyers_session[1] else "FYERS session: not connected · Yahoo fallback will be used.")
        if fo_error: st.warning(fo_error)
        st.caption("Stock history uses FYERS first when authenticated; Yahoo fills failed or insufficient FYERS symbols. NIFTY benchmark history uses Yahoo Finance.")
    if not all_symbols:
        st.warning("No sector constituents are available; rankings are withheld.")
        return
    with st.spinner(f"Loading daily OHLCV for {len(all_symbols)} unique constituents…"):
        price_map, fyers_count, yahoo_count = _build_price_matrix(all_symbols, fyers_session)
        benchmark_raw = _download_daily(("^NSEI","^CRSLDX"))
    nifty = _series(benchmark_raw,"^NSEI","Close")
    nifty500 = _series(benchmark_raw,"^CRSLDX","Close")
    if not price_map or len(nifty)<65:
        st.error("Insufficient stock or NIFTY history. No rankings have been fabricated.")
        return
    def _returns(series):
        return {n:(float(series.iloc[-1])/float(series.iloc[-n-1])-1)*100 if len(series)>n and float(series.iloc[-n-1]) else np.nan for n in (5,21,63)}
    nr, n5r = _returns(nifty), _returns(nifty500)
    micro_df, micro_membership = _build_microsector_weakness(price_map, micro_sectors, nifty500)
    canonical_micro_zones = st.session_state.get("master_microsector_rotation_zones", {})
    canonical_sector_zones = st.session_state.get("master_sector_rotation_zones", {})
    if not canonical_micro_zones or not canonical_sector_zones:
        st.error("Canonical dashboard rotation zones are not initialized in this session. Open Main Dashboard once and allow Sector and Microsector Rotation to finish loading, then return here. Weakness confirmation is withheld; this radar will not calculate competing zones.")
        return
    if not micro_df.empty:
        micro_df["Zone"] = micro_df["Microsector"].map(canonical_micro_zones).fillna("Insufficient data")
        micro_df["Microsector weak"] = micro_df["Zone"].isin(["Weakening", "Lagging"])
    micro_zone_lookup = dict(zip(micro_df["Microsector"], micro_df["Zone"])) if not micro_df.empty else {}
    def _stock_micro_status(symbol):
        names = micro_membership.get(symbol, [])
        if not names:
            return "", "Unmapped", False, "Unmapped"
        zones = [micro_zone_lookup.get(name, "Insufficient data") for name in names]
        if any(zone == "Insufficient data" for zone in zones):
            status, weak = "Insufficient data", False
        elif all(zone in {"Weakening", "Lagging"} for zone in zones):
            status, weak = "Weak", True
        elif all(zone in {"Leading", "Improving"} for zone in zones):
            status, weak = "Strong", False
        else:
            status, weak = "Mixed", False
        detail = "; ".join(f"{name}: {zone}" for name, zone in zip(names, zones))
        return ", ".join(names), detail, weak, status
    st.caption(f"Price coverage: FYERS primary {fyers_count} symbols · Yahoo fallback attempted for {yahoo_count} symbols · usable stock histories: {len(price_map)} / {len(all_symbols)} · index benchmarks: Yahoo Finance.")
    if fyers_session and fyers_count == 0:
        st.warning("FYERS is connected, but returned no usable history for this radar universe. Yahoo fallback is supplying stock prices. Check FYERS symbol format, history API response and access entitlement.")
    if len(price_map) < len(all_symbols):
        st.warning(f"{len(all_symbols) - len(price_map)} mapped constituents have no usable history after FYERS and Yahoo attempts; only stocks with sufficient history are included.")
    stock_rows=[]
    for symbol in all_symbols:
        frame=price_map.get(symbol,pd.DataFrame())
        close=pd.to_numeric(frame.get("Close",pd.Series(dtype=float)),errors="coerce").dropna().sort_index()
        volume=pd.to_numeric(frame.get("Volume",pd.Series(dtype=float)),errors="coerce").dropna().sort_index()
        m=_metrics(close,volume)
        if not m: continue
        memberships = sector_membership.get(symbol) or ["Outside mapped sector baskets"]
        for sector in memberships:
            row = dict(m)
            micro_names, micro_zones, micro_weak, micro_status = _stock_micro_status(symbol)
            early_weakness = _early_weakness_signal(frame)
            row.update(early_weakness)
            row.update({"Stock":symbol.removesuffix(".NS"),"Sector":sector,
                "Microsector(s)": micro_names, "Microsector zone(s)": micro_zones,
                "Microsector status": micro_status, "Microsector weak": micro_weak,
                "1M RS vs NIFTY (pp)":m["1M %"]-nr[21] if pd.notna(nr[21]) else np.nan,
                "3M RS vs NIFTY (pp)":m["3M %"]-nr[63] if pd.notna(nr[63]) else np.nan,
                "1M RS vs NIFTY 500 (pp)":m["1M %"]-n5r[21] if pd.notna(n5r[21]) and pd.notna(m["1M %"]) else np.nan,
                "3M RS vs NIFTY 500 (pp)":m["3M %"]-n5r[63] if pd.notna(n5r[63]) and pd.notna(m["3M %"]) else np.nan,
                "F&O eligible":symbol in fo})
            stock_rows.append(row)
    stocks=pd.DataFrame(stock_rows)
    if stocks.empty:
        st.warning("No constituents returned enough history for the 200-day EMA calculations.")
        return
    sector_return_lookup = stocks.groupby("Sector")["1M %"].mean().to_dict()
    stocks["1M RS vs sector basket (pp)"] = stocks.apply(
        lambda row: row["1M %"] - sector_return_lookup.get(row["Sector"], np.nan)
        if pd.notna(row["1M %"]) else np.nan, axis=1)
    sector_rows=[]
    for sector,frame in stocks[stocks["Sector"] != "Outside mapped sector baskets"].groupby("Sector"):
        sector_rows.append({"Sector":sector,"Stocks measured":frame["Stock"].nunique(),
            "Average 1W %":frame["1W %"].mean(),"Average 1M %":frame["1M %"].mean(),"Average 3M %":frame["3M %"].mean(),
            "1M RS vs NIFTY (pp)":frame["1M RS vs NIFTY (pp)"].mean(),"3M RS vs NIFTY (pp)":frame["3M RS vs NIFTY (pp)"].mean(),
            "1M RS vs NIFTY 500 (pp)":frame["1M RS vs NIFTY 500 (pp)"].mean(),
            "Below Daily 200 EMA %":frame["Below Daily 200 EMA"].mean()*100,
            "Below Weekly 200 EMA %":frame["Below Weekly 200 EMA"].mean()*100,
            "Fresh bearish crosses":int(frame["Fresh bearish 200 EMA cross"].sum())})
    sectors=pd.DataFrame(sector_rows)
    score_cols=[("Average 1M %",25,True),("Average 3M %",25,True),("Below Daily 200 EMA %",25,False),("Below Weekly 200 EMA %",25,False)]
    sectors["Weakness score"]=sum(sectors[col].rank(pct=True,ascending=asc)*weight for col,weight,asc in score_cols)
    sectors=sectors.sort_values("Weakness score",ascending=False).reset_index(drop=True)
    sectors.insert(0,"Rank",np.arange(1,len(sectors)+1))
    st.markdown("### 1. Weak Sector Ranking")
    st.caption("Sector membership comes only from the canonical 221-stock F&O master. The ranking metrics are a separate bearish-risk score; the Sector weak confirmation below follows the Main Dashboard canonical rotation zone.")
    st.dataframe(_style_sector_table(sectors).format({c:"{:.1f}" for c in sectors.select_dtypes(include="number").columns if c not in {"Rank","Stocks measured","Fresh bearish crosses"}}),use_container_width=True,hide_index=True)
    st.download_button("⬇ Download weak sector ranking",sectors.to_csv(index=False).encode("utf-8-sig"),"weak_sector_ranking.csv","text/csv",key="weak_sector_csv")
    st.markdown("### 2. Microsector Weakness Confirmation")
    if micro_df.empty:
        st.warning("Microsector data is unavailable; bearish stock confirmations are withheld.")
    else:
        zone_order = {"Lagging": 0, "Weakening": 1, "Improving": 2, "Leading": 3, "Insufficient data": 4}
        micro_display = micro_df.copy()
        micro_display["_order"] = micro_display["Zone"].map(zone_order).fillna(4)
        micro_display = micro_display.sort_values(["_order", "1M RS vs NIFTY 500 (pp)"], ascending=[True, True]).drop(columns="_order")
        st.caption("Uses the shared canonical F&O microsector baskets and Main Dashboard rotation zones. NIFTY 500 is used only as a benchmark. Weak = Lagging or Weakening. For stocks with multiple microsector memberships, every mapped microsector must be weak; mixed or insufficient memberships do not qualify.")
        st.dataframe(micro_display, use_container_width=True, hide_index=True)
        st.download_button("⬇ Download microsector weakness ranking", micro_display.to_csv(index=False).encode("utf-8-sig"), "weak_microsector_ranking.csv", "text/csv", key="weak_microsector_csv")
    st.markdown("### 4. Weak F&O Stocks")
    outside = stocks[(stocks["F&O eligible"]) & (stocks["Sector"] == "Outside mapped sector baskets")].copy()
    outside = outside.sort_values(["1M RS vs NIFTY 500 (pp)", "3M RS vs NIFTY 500 (pp)"], ascending=[True, True])
    st.markdown("#### F&O Stocks – Outside Sector Baskets")
    st.caption("All 221 master stocks are assigned to their supplied sector and microsector; this section is retained for any future unassigned master entries.")
    outside_cols = ["Stock", "Microsector(s)", "Microsector zone(s)", "Microsector status", "Price", "1W %", "1M %", "3M %", "1M RS vs NIFTY (pp)",
                    "1M RS vs NIFTY 500 (pp)", "Daily 200 EMA gap %", "Weekly 200 EMA gap %",
                    "Below Daily 200 EMA", "Below Weekly 200 EMA", "Fresh bearish 200 EMA cross",
                    "20D low breakdown", "Volume / 20D avg", "Data date"]
    if outside.empty:
        st.info("No outside-basket stocks are present in the canonical F&O master.")
    else:
        st.dataframe(_style_stock_table(outside[outside_cols].drop_duplicates(subset=["Stock"])),
                     use_container_width=True, hide_index=True)

    fo_stocks=stocks[stocks["F&O eligible"]].copy()
    st.caption(f"F&O coverage: {fo_stocks['Stock'].nunique()} verified F&O stocks with usable price history across {fo_stocks['Sector'].nunique()} mapped sector baskets.")
    sector_weak_lookup = {
        sector: zone in {"Weakening", "Lagging"}
        for sector, zone in canonical_sector_zones.items()
    }
    fo_stocks["Sector weak"] = fo_stocks["Sector"].map(sector_weak_lookup).fillna(False)
    if fo_stocks.empty:
        st.warning("No canonical F&O stocks have sufficient history. Shortlists are withheld.")
        return
    st.markdown("### 3. Early Weakness — Technical + Sector/Microsector Confirmation")
    st.caption("Exact conjunction of the supplied daily 16-condition setup, additionally gated by the shared canonical rotation zones. A stock appears only when its parent sector AND every mapped microsector are Weakening or Lagging. Mixed, strong, or insufficient zone data is excluded.")
    early = fo_stocks[
        fo_stocks["Early weakness technical setup"].fillna(False)
        & fo_stocks["Sector weak"].fillna(False)
        & fo_stocks["Microsector weak"].fillna(False)
    ].copy()
    early_cols = ["Stock", "Sector", "Sector weak", "Microsector(s)", "Microsector zone(s)",
                  "Microsector status", "Early weakness conditions passed", "Early weakness RSI",
                  "Early weakness EMA20", "Early weakness volume / 20D avg",
                  "1W %", "1M %", "Price", "Early weakness data date"]
    if early.empty:
        st.info("No stocks currently satisfy all technical conditions plus weak/lagging parent-sector and microsector confirmation. No partial matches are promoted.")
    else:
        early = early.sort_values(
            ["Early weakness conditions passed", "Early weakness volume / 20D avg"],
            ascending=[False, False]
        ).drop_duplicates(subset=["Stock"])
        st.dataframe(_style_stock_table(early[early_cols]), use_container_width=True, hide_index=True)
    st.download_button("⬇ Download early weakness confirmed stocks",
        early.to_csv(index=False).encode("utf-8-sig"),
        "early_weakness_sector_microsector_confirmed.csv", "text/csv", key="early_weakness_confirmed_csv")
    with st.expander("View the 16 technical conditions used"):
        st.markdown("""
        1. 14-day average volume ≥ 100,000
        2. 14-day average close ≥ ₹25
        3. Previous close above EMA20; current close below EMA20
        4. Current close below the previous 10-session low
        5. Volume > 1.5 × 20-day average volume
        6. Open equals high
        7. Close lies in the bottom 25% of the day's range
        8. RSI(14) crosses below 50
        9. Slow stochastic %K(5,3) crosses below %D(5,3)
        10. Slow stochastic %K and %D both remain above 40
        11. Close below SMA50
        12. -DI(14) > +DI(14)
        13. Close ≥ 93% of EMA20
        14. Close ≥ 90% of the close five sessions ago
        """)
    fo_stocks["Bearish confirmations"]=fo_stocks[["Below Daily 200 EMA","Below Weekly 200 EMA","Fresh bearish 200 EMA cross","20D low breakdown"]].sum(axis=1)
    fo_stocks["Classification"]=np.select(
        [(fo_stocks["Sector weak"] & fo_stocks["Microsector weak"] & fo_stocks["Below Daily 200 EMA"] & fo_stocks["Below Weekly 200 EMA"] & (fo_stocks["Volume / 20D avg"]>=1.2) & (fo_stocks["1M RS vs NIFTY 500 (pp)"]<0)),
         ((fo_stocks["Fresh bearish 200 EMA cross"] | fo_stocks["20D low breakdown"]) & fo_stocks["Microsector weak"])],
        ["A · High-conviction weakness","C · Early breakdown watch"],default="B · Weak / developing")
    fo_stocks=fo_stocks.sort_values(["Bearish confirmations","1M RS vs NIFTY 500 (pp)","3M RS vs NIFTY 500 (pp)"],ascending=[False,True,True])
    display=["Stock","Sector","Sector weak","Microsector(s)","Microsector zone(s)","Microsector status","Microsector weak","Classification","Price","1W %","1M %","3M %","1M RS vs NIFTY (pp)","1M RS vs NIFTY 500 (pp)","1M RS vs sector basket (pp)","3M RS vs NIFTY 500 (pp)","Daily 200 EMA gap %","Weekly 200 EMA gap %","Volume / 20D avg","Fresh bearish 200 EMA cross","20D low breakdown","Data date"]
    fo_display = fo_stocks[display].drop_duplicates(subset=["Stock"]).head(150)
    st.dataframe(_style_stock_table(fo_display),use_container_width=True,hide_index=True)
    st.download_button("⬇ Download weak F&O stocks",fo_stocks.to_csv(index=False).encode("utf-8-sig"),"weak_fo_stocks.csv","text/csv",key="weak_fo_csv")
    st.markdown("### 5. Fresh Breakdown Watchlist")
    fresh=fo_stocks[fo_stocks["Fresh bearish 200 EMA cross"] | fo_stocks["20D low breakdown"]].copy()
    fresh_display = fresh[display].drop_duplicates(subset=["Stock"])
    if fresh_display.empty:
        st.info(f"No fresh bearish 200-EMA cross or 20-day low breakdown is confirmed among {fo_stocks['Stock'].nunique()} F&O stocks with sufficient history. This is a zero-signal result for the available data.")
    else:
        st.dataframe(_style_stock_table(fresh_display),use_container_width=True,hide_index=True)
    st.download_button("⬇ Download fresh breakdown watchlist",fresh.to_csv(index=False).encode("utf-8-sig"),"fresh_breakdown_watchlist.csv","text/csv",key="fresh_breakdown_csv")
    st.markdown("### 6. Shortlist for Analysis")
    shortlist=fo_stocks[fo_stocks["Classification"]=="A · High-conviction weakness"].drop_duplicates(subset=["Stock"]).head(20)
    if shortlist.empty:
        st.info(f"No stock meets all high-conviction conditions: weak sector and weak microsector, below daily and weekly 200 EMA, volume at least 1.2× its prior 20-day average, and negative 1M relative strength versus NIFTY 500. {fo_stocks['Stock'].nunique()} F&O stocks were evaluated; no qualifying setup is being forced.")
    else:
        st.dataframe(_style_stock_table(shortlist[display]),use_container_width=True,hide_index=True)
    st.download_button("⬇ Download analysis shortlist",shortlist.to_csv(index=False).encode("utf-8-sig"),"weakness_analysis_shortlist.csv","text/csv",key="weakness_shortlist_csv")
    st.info("Research filter only, not a short-entry instruction. Confirm liquidity, event risk, derivative constraints and price structure before acting. Extended declines can reverse sharply.")


def render_fresh_breakdown_scan(fyers_session=None):
    """Dedicated strict fresh-breakdown scan using the canonical F&O master and shared rotation zones."""
    st.markdown("## Fresh Breakdown Scanner")
    st.caption("Strict fresh 20-session low breakdown scan. The CURRENT parent-sector zone and every mapped microsector CURRENT zone must be Weakening or Lagging. Prior zone does not matter: Leading → Weakening and Improving → Weakening transitions qualify once the current zone is Weakening.")
    canonical_baskets, metadata, _ = load_canonical_microsectors()
    sector_members, micro_membership = {}, {}
    for microsector, (parent, symbols) in canonical_baskets.items():
        sector_members.setdefault(parent, set()).update(symbols)
        for symbol in symbols:
            micro_membership.setdefault(symbol, []).append(microsector)
    sector_membership = {}
    for sector, symbols in sector_members.items():
        for symbol in symbols:
            sector_membership.setdefault(symbol, []).append(sector)
    universe = sorted(sector_membership)
    if not universe:
        st.warning("The canonical F&O master returned no constituents. Scan withheld.")
        return
    sector_zones = st.session_state.get("master_sector_rotation_zones", {})
    micro_zones = st.session_state.get("master_microsector_rotation_zones", {})
    if not sector_zones or not micro_zones:
        st.error("Canonical sector/microsector rotation zones are not initialized. Open the Sector & Microsector Dashboard, allow its rotation calculations to finish, then return to this tab.")
        return
    with st.spinner(f"Scanning {len(universe)} canonical F&O stocks for fresh breakdowns…"):
        price_map, fyers_count, yahoo_count = _build_price_matrix(universe, fyers_session)
        benchmark_raw = _download_daily(("^CRSLDX",))
    benchmark = _series(benchmark_raw, "^CRSLDX", "Close")
    if len(benchmark) < 22:
        st.error("NIFTY 500 benchmark history is unavailable. Relative-strength confirmation cannot be calculated; scan withheld.")
        return
    benchmark_return = (float(benchmark.iloc[-1]) / float(benchmark.iloc[-22]) - 1) * 100
    # Evaluate the current canonical zone only. A transition from Leading or Improving
    # into Weakening qualifies immediately; no prior-zone restriction is applied.
    weak_zones = {"Weakening", "Lagging"}
    rows = []
    for symbol in universe:
        frame = price_map.get(symbol, pd.DataFrame())
        if frame.empty or not all(col in frame.columns for col in ("High", "Low", "Close", "Volume")):
            continue
        close = pd.to_numeric(frame["Close"], errors="coerce")
        low = pd.to_numeric(frame["Low"], errors="coerce")
        volume = pd.to_numeric(frame["Volume"], errors="coerce")
        clean = pd.concat({"Close": close, "Low": low, "Volume": volume}, axis=1).dropna().sort_index()
        if len(clean) < 55:
            continue
        c, lo, vol = clean["Close"], clean["Low"], clean["Volume"]
        ema20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
        prior20_low = lo.shift(1).rolling(20, min_periods=20).min()
        avg20_volume = vol.shift(1).rolling(20, min_periods=20).mean()
        if len(c) < 22 or pd.isna(prior20_low.iloc[-1]) or pd.isna(avg20_volume.iloc[-1]) or avg20_volume.iloc[-1] <= 0:
            continue
        price = float(c.iloc[-1])
        ema = float(ema20.iloc[-1])
        low20 = float(prior20_low.iloc[-1])
        vol_ratio = float(vol.iloc[-1] / avg20_volume.iloc[-1])
        stock_return = (price / float(c.iloc[-22]) - 1) * 100
        relative_strength = stock_return - benchmark_return
        fresh_low = price < low20
        below_ema = price < ema
        volume_confirmed = vol_ratio > 1.2
        rs_confirmed = relative_strength < 0
        sectors = sector_membership.get(symbol, [])
        micros = micro_membership.get(symbol, [])
        sector_states = [str(sector_zones.get(x, "Insufficient data")).strip() for x in sectors]
        micro_states = [str(micro_zones.get(x, "Insufficient data")).strip() for x in micros]
        sector_confirmed = bool(sector_states) and all(x in weak_zones for x in sector_states)
        micro_confirmed = bool(micro_states) and all(x in weak_zones for x in micro_states)
        if not (fresh_low and below_ema and volume_confirmed and rs_confirmed and sector_confirmed and micro_confirmed):
            continue
        breakdown_depth = (low20 - price) / low20 * 100 if low20 else 0.0
        # Rank deeper fresh breaks, stronger relative underperformance and volume expansion first.
        strength = (max(0.0, breakdown_depth) * 2.0) + (max(0.0, -relative_strength) * 1.5) + (vol_ratio * 2.0)
        rows.append({
            "Stock": symbol.removesuffix(".NS"),
            "Sector": ", ".join(sectors),
            "Sector zone": ", ".join(sector_states),
            "Microsector": ", ".join(micros),
            "Microsector zone": ", ".join(micro_states),
            "Price": price,
            "EMA 20": ema,
            "Volume ratio": vol_ratio,
            "Relative strength vs NIFTY 500 (pp)": relative_strength,
            "Prior 20D low": low20,
            "Breakdown depth %": breakdown_depth,
            "Fresh breakdown date": clean.index[-1].strftime("%d %b %Y"),
            "Confirmation status": "Confirmed · all 6 checks",
            "Breakdown strength score": strength,
        })
    result = pd.DataFrame(rows)
    count = len(result)
    st.metric("Fresh breakdown count", count)
    st.caption(f"Universe: {len(universe)} canonical F&O stocks · usable price histories: {len(price_map)} · FYERS primary: {fyers_count} · Yahoo fallback attempts: {yahoo_count} · NIFTY 500 benchmark return (1M): {benchmark_return:+.2f}%.")
    st.caption("All six checks are mandatory. Sector and microsector confirmation uses their CURRENT canonical zones only: Weakening or Lagging qualifies, including fresh transitions from Leading or Improving into Weakening. Leading, Improving, Mixed and Insufficient Data do not qualify.")
    if result.empty:
        try:
            from public_data_publisher import publish_dataset
            publish_dataset(
                "fresh-breakdown",
                pd.DataFrame(columns=["Stock", "Sector", "Sector zone", "Microsector", "Microsector zone",
                                      "Price", "EMA 20", "Volume ratio", "Relative strength vs NIFTY 500 (pp)",
                                      "Prior 20D low", "Breakdown depth %", "Fresh breakdown date",
                                      "Confirmation status", "Breakdown strength score"]),
                {"universe": "221 canonical F&O stocks", "qualifying_stocks": 0,
                 "benchmark": "NIFTY 500", "confirmation": "All six strict checks required"},
            )
        except Exception:
            pass
        st.info("No stock currently meets all fresh-breakdown conditions. No partial matches are included.")
        return
    result = result.sort_values(
        ["Breakdown strength score", "Relative strength vs NIFTY 500 (pp)", "Volume ratio"],
        ascending=[False, True, False]
    ).reset_index(drop=True)
    result.insert(0, "Rank", np.arange(1, len(result) + 1))
    try:
        from public_data_publisher import publish_dataset
        publish_dataset(
            "fresh-breakdown",
            result.copy(),
            {"universe": "221 canonical F&O stocks", "qualifying_stocks": int(len(result)),
             "benchmark": "NIFTY 500", "benchmark_1m_return_pct": benchmark_return,
             "confirmation": "All six strict checks required"},
        )
    except Exception:
        pass
    st.markdown("### Strongest fresh breakdown candidates")
    st.dataframe(result.head(20).style.format({
        "Price": "₹{:.2f}", "EMA 20": "₹{:.2f}", "Volume ratio": "{:.2f}x",
        "Relative strength vs NIFTY 500 (pp)": "{:+.2f}", "Prior 20D low": "₹{:.2f}",
        "Breakdown depth %": "{:.2f}%", "Breakdown strength score": "{:.2f}"
    }), use_container_width=True, hide_index=True)
    st.download_button("⬇ Download all fresh breakdown candidates",
        result.to_csv(index=False).encode("utf-8-sig"),
        "fresh_breakdown_candidates.csv", "text/csv", key="dedicated_fresh_breakdown_csv")
