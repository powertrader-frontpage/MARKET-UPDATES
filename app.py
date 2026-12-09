from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo
import json
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
import nse500_screener as nse500_data
from nse500_screener import render_nse500_screener
from hourly_strength_screener import render_hourly_strength_screener
from canonical_microsector import (
    load_canonical_microsectors,
    canonical_microsector_lookup,
    map_to_canonical_price_ticker,
    relative_rotation_zone,
    rotation_zone_from_relative_strength,
)
from ranking_snapshot import save_ranking_snapshot_to_github
from price_symbol_aliases import load_price_symbol_aliases, map_price_symbol
from pathlib import Path

import hashlib
import hmac
import secrets
import time
import re
from urllib.parse import urlencode

st.set_page_config(page_title="Market Intelligence Terminal", page_icon="📈", layout="wide")

# The uploaded 221-stock F&O master is the only stock membership and classification source.

# Weekly rotation history is stored in the repository; the token is read only from Streamlit Secrets.
ROTATION_ZONE_CELL_COLORS = {
    "Leading": ("#166534", "#ffffff"),
    "Improving": ("#1d4ed8", "#ffffff"),
    "Weakening": ("#b45309", "#ffffff"),
    "Lagging": ("#b91c1c", "#ffffff"),
}

def _rotation_zone_cell_css(value):
    text_value = str(value).strip()
    zone = next((name for name in ROTATION_ZONE_CELL_COLORS if text_value == name), None)
    if zone is None:
        return ""
    background, foreground = ROTATION_ZONE_CELL_COLORS[zone]
    return f"background-color: {background}; color: {foreground}; font-weight: 700;"

def _zone_streak_details(zone_series):
    """Return consecutive completed sessions and entry date for the latest valid zone."""
    if zone_series is None:
        return 0, None
    series = pd.Series(zone_series).dropna()
    series = series[series.astype(str).isin(["Leading", "Improving", "Weakening", "Lagging"])]
    if series.empty:
        return 0, None
    current = str(series.iloc[-1])
    streak = 0
    for value in reversed(series.astype(str).tolist()):
        if value != current:
            break
        streak += 1
    entry_index = series.index[-streak]
    try:
        entry_date = pd.to_datetime(entry_index).strftime("%d %b %Y")
    except Exception:
        entry_date = str(entry_index)
    return streak, entry_date


def _style_rotation_table(frame, zone_columns=(), transition_columns=()):
    """Apply consistent positive/negative colors to rotation and confirmation data."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return frame
    styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
    positive_css = "color: #22c55e; font-weight: 700;"
    negative_css = "color: #ef4444; font-weight: 700;"
    neutral_css = "color: #d1d5db;"
    for column in frame.columns:
        label = str(column).strip().lower()
        if column == "EMA Alignment":
            alignment_colors = {
                "Bullish aligned": "background-color: #166534; color: #ffffff; font-weight: 700;",
                "Early recovery": "background-color: #a16207; color: #ffffff; font-weight: 700;",
                "Pullback": "background-color: #c2410c; color: #ffffff; font-weight: 700;",
                "Bearish aligned": "background-color: #b91c1c; color: #ffffff; font-weight: 700;",
                "Insufficient data": "background-color: #4b5563; color: #ffffff; font-weight: 700;",
            }
            styles[column] = frame[column].map(lambda value: alignment_colors.get(str(value).strip(), ""))
            continue
        if column == "Trend priority":
            priority_colors = {
                "A · High-conviction trend": "background-color: #166534; color: #ffffff; font-weight: 700;",
                "B · Bullish / partial confirmation": "background-color: #1d4ed8; color: #ffffff; font-weight: 700;",
                "C · Developing / mixed trend": "background-color: #4b5563; color: #ffffff; font-weight: 700;",
            }
            styles[column] = frame[column].map(lambda value: priority_colors.get(str(value).strip(), ""))
            continue
        if column == "Breakout classification":
            breakout_colors = {
                "Fresh breakout · Healthy": "background-color: #166534; color: #ffffff; font-weight: 700;",
                "Fresh breakout · Stretched": "background-color: #a16207; color: #ffffff; font-weight: 700;",
                "Extended breakout · Avoid chasing": "background-color: #b91c1c; color: #ffffff; font-weight: 700;",
                "Early recovery · Daily cross": "background-color: #1d4ed8; color: #ffffff; font-weight: 700;",
            }
            styles[column] = frame[column].map(lambda value: breakout_colors.get(str(value).strip(), ""))
            continue
        if column == "Early Recovery watch":
            styles[column] = frame[column].astype(str).map(
                lambda value: "background-color: #a16207; color: #ffffff; font-weight: 700;"
                if value.startswith("Yes") else ""
            )
            continue
        if column in zone_columns:
            styles[column] = frame[column].map(_rotation_zone_cell_css)
            continue
        if column in transition_columns:
            def _transition_css(value):
                text_value = str(value).strip()
                target = text_value.split("→")[-1].strip()
                zone = next((name for name in ROTATION_ZONE_CELL_COLORS if target == name or target.startswith(name + " ")), None)
                if zone:
                    return _rotation_zone_cell_css(zone)
                if "leading" in text_value.lower() or "improving" in text_value.lower():
                    return positive_css
                if "weakening" in text_value.lower() or "lagging" in text_value.lower():
                    return negative_css
                return ""
            styles[column] = frame[column].map(_transition_css)
            continue
        values = frame[column]
        # Color only metrics where the sign/level has a meaningful directional interpretation.
        directional_numeric = (
            "%" in label or "relative return" in label or "vs nifty" in label
            or "net flow" in label or "net equity investment" in label
            or "breadth" in label or label == "score"
        )
        if directional_numeric:
            numeric = pd.to_numeric(values, errors="coerce")
            styles[column] = numeric.map(
                lambda value: positive_css if pd.notna(value) and value > 0
                else negative_css if pd.notna(value) and value < 0 else neutral_css
            )
        elif label == "mfi 14":
            numeric = pd.to_numeric(values, errors="coerce")
            styles[column] = numeric.map(
                lambda value: positive_css if pd.notna(value) and value >= 50
                else negative_css if pd.notna(value) and value < 50 else ""
            )
        elif "flow signal" in label or label == "flow signal":
            styles[column] = values.astype(str).str.lower().map(
                lambda value: positive_css if "inflow" in value or value == "positive" or "strong inflow" in value
                else negative_css if "outflow" in value or "distribution" in value
                else neutral_css if value in ("flat", "normal", "unavailable", "nan") else ""
            )
        elif "volume signal" in label:
            styles[column] = values.astype(str).str.lower().map(
                lambda value: positive_css if value in ("expansion", "elevated")
                else neutral_css if value in ("normal", "unavailable", "nan") else ""
            )
    return frame.style.apply(lambda _: styles, axis=None)

ROTATION_HISTORY_PATH = "data/weekly_rotation_history.json"
ROTATION_HISTORY_REPO = "powertrader-frontpage/MARKET-UPDATES"
ROTATION_HISTORY_BRANCH = "phase1-fyers-main-dashboard-data"

def _rotation_history_headers():
    try:
        token = str(st.secrets["MARKET_HISTORY_GITHUB_TOKEN"]).strip()
    except Exception:
        token = ""
    if not token:
        return None
    return {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"}

def _rotation_history_read():
    headers = _rotation_history_headers()
    if not headers:
        return None, None, "Add MARKET_HISTORY_GITHUB_TOKEN to Streamlit Secrets."
    url = f"https://api.github.com/repos/{ROTATION_HISTORY_REPO}/contents/{ROTATION_HISTORY_PATH}"
    try:
        response = requests.get(url, headers=headers, params={"ref": ROTATION_HISTORY_BRANCH}, timeout=15)
        if response.status_code == 404:
            return {"snapshots": []}, None, None
        response.raise_for_status()
        payload = response.json()
        raw = __import__("base64").b64decode(payload.get("content", "")).decode("utf-8").strip()
        # GitHub may return an existing zero-byte file with empty content.
        # Treat it as a new archive so the first snapshot can initialise it safely.
        if not raw:
            return {"schema_version": 1, "updated_at": None, "snapshots": []}, payload.get("sha"), None
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("snapshots"), list):
            raise ValueError("History file has an unexpected format.")
        return data, payload.get("sha"), None
    except Exception as exc:
        return None, None, f"History read failed ({exc.__class__.__name__})."

def _rotation_json_records(frame):
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return []
    safe = frame.copy().replace({np.nan: None})
    return json.loads(safe.to_json(orient="records", date_format="iso"))

def save_weekly_rotation_snapshot(sector_frame, micro_frame, stock_frame, force=False):
    headers = _rotation_history_headers()
    if not headers:
        return False, "Configure MARKET_HISTORY_GITHUB_TOKEN in Streamlit Secrets to enable GitHub history."
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    iso = now.isocalendar()
    week_key = f"{iso.year}-W{iso.week:02d}"
    data, sha, error = _rotation_history_read()
    if error:
        return False, error
    snapshots = data.get("snapshots", [])
    existing = next((x for x in snapshots if x.get("week") == week_key), None)
    # Keep one snapshot per week. A later Friday capture may replace an earlier manual baseline.
    if existing and existing.get("captured_date") == now.strftime("%Y-%m-%d"):
        return True, f"This week's snapshot is already saved ({week_key})."
    if existing and not force and now.weekday() != 4:
        return True, f"This week's snapshot already exists ({week_key}); Friday's automatic capture can refresh it."
    snapshot = {
        "week": week_key, "captured_at": now.isoformat(), "captured_date": now.strftime("%Y-%m-%d"),
        "data_date": now.strftime("%Y-%m-%d"),
        "sector_rotation": _rotation_json_records(sector_frame),
        "micro_sector_rotation": _rotation_json_records(micro_frame),
        "micro_sector_stocks": _rotation_json_records(stock_frame),
    }
    snapshots = [x for x in snapshots if x.get("week") != week_key]
    snapshots.append(snapshot)
    snapshots = sorted(snapshots, key=lambda x: x.get("week", ""))[-60:]
    body = json.dumps({"schema_version": 1, "updated_at": now.isoformat(), "snapshots": snapshots},
                      ensure_ascii=False, separators=(",", ":"))
    import base64
    payload = {"message": f"Archive weekly market rotation snapshot {week_key}",
               "content": base64.b64encode(body.encode("utf-8")).decode("ascii"),
               "branch": ROTATION_HISTORY_BRANCH}
    if sha:
        payload["sha"] = sha
    try:
        response = requests.put(
            f"https://api.github.com/repos/{ROTATION_HISTORY_REPO}/contents/{ROTATION_HISTORY_PATH}",
            headers=headers, json=payload, timeout=25
        )
        response.raise_for_status()
        return True, f"Saved weekly rotation snapshot {week_key} to GitHub."
    except Exception as exc:
        return False, f"GitHub archive write failed ({exc.__class__.__name__})."


st.markdown("""
<style>
.block-container{max-width:1600px;padding-top:2rem;padding-bottom:1.25rem;padding-left:clamp(.8rem,2vw,1.6rem);padding-right:clamp(.8rem,2vw,1.6rem)}
/* Consistent dashboard rhythm: tighter vertical flow without crowding content. */
div[data-testid="stVerticalBlock"]{gap:.62rem}
div[data-testid="stHorizontalBlock"]{gap:.8rem;align-items:stretch}
div[data-testid="stElementContainer"]{margin-bottom:0}
h1{letter-spacing:-.6px;margin:.35rem 0 .35rem;line-height:1.25}
h2{letter-spacing:-.35px;margin:.65rem 0 .3rem}
h3{letter-spacing:-.2px;margin:.45rem 0 .2rem}
[data-testid="stMetric"]{border-left:4px solid #64748b;background:rgba(100,120,145,.08);border:1px solid rgba(120,140,160,.25);padding:10px 12px;border-radius:11px;min-height:88px}
.signal-good [data-testid="stMetric"]{border-left-color:#22c55e}
.signal-bad [data-testid="stMetric"]{border-left-color:#ef4444}
.signal-neutral [data-testid="stMetric"]{border-left-color:#f59e0b}
div[data-testid="stExpander"]{border:1px solid rgba(148,163,184,.3);border-radius:11px;overflow:hidden;margin:.12rem 0}
div[data-testid="stExpander"] summary{font-weight:750;color:#25d6b1;padding:.35rem .55rem}
div[data-testid="stExpander"] summary p{background:linear-gradient(90deg,#20d6a5,#38bdf8,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent;font-weight:800;letter-spacing:.15px}
div[data-testid="stDataFrame"]{border-radius:10px;overflow:hidden;max-width:100%}
[data-testid="stMetricDelta"] svg{display:inline-block}
[data-testid="stMetricDelta"] [data-testid="stMarkdownContainer"]{font-weight:650}
[data-testid="stMetricDelta"][data-testid*="positive"],[data-testid="stMetricDelta"] svg[fill="green"]{color:#22c55e}
[data-testid="stPlotlyChart"]{margin:.1rem 0 .25rem}
button[kind="secondary"]{border-radius:8px}
.small-note{font-size:.85rem;opacity:.8}
@media(max-width:700px){
 .block-container{padding-left:.65rem;padding-right:.65rem;padding-top:1.6rem;padding-bottom:1rem}
 div[data-testid="stVerticalBlock"]{gap:.48rem}
 div[data-testid="stHorizontalBlock"]{gap:.45rem}
 [data-testid='stMetricValue']{font-size:1.25rem}
 [data-testid="stMetric"]{padding:8px 9px;min-height:78px}
 h1{font-size:1.65rem;line-height:1.3;margin:.4rem 0 .35rem}h2{font-size:1.3rem}h3{font-size:1.08rem}
 div[data-testid="stExpander"] summary{padding:.25rem .4rem}
}
</style>
""", unsafe_allow_html=True)

st.title("📈 Market Intelligence Terminal")
st.caption("Free hybrid edition · No broker API · Source-labelled data · Missing data stays missing")

INDEXES = {
    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK",
    "India VIX": "^INDIAVIX",
    "Brent Crude": "BZ=F",
    "USD/INR": "INR=X",
    "INFY": "INFY.NS",
    "WIPRO": "WIPRO.NS",
    "RELIANCE": "RELIANCE.NS",
    "HDFCBANK": "HDFCBANK.NS",
}
# Compatibility argument for the hourly screener; stock and group membership
# are derived entirely from the canonical F&O microsector baskets.
SECTOR_TICKERS = {}

@st.cache_data(ttl=21600, show_spinner=False)
def fetch_latest_fpi_sector_report():
    """Fetch and validate the latest NSDL fortnightly sector-wise FPI equity net-investment data."""
    from datetime import date
    from calendar import monthrange
    from bs4 import BeautifulSoup

    base_url = "https://pilot.fpi.nsdl.co.in/StaticReports/Fortnightly_Sector_wise_FII_Investment_Data/"
    selection_url = "https://www.fpi.nsdl.co.in/web/Reports/FPI_Fortnightly_Selection.aspx"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; MarketTerminal/1.0)", "Accept": "text/html,application/xhtml+xml"}
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()

    candidate_dates = []
    for offset in range(0, 5):
        month_start = (today.replace(day=1) - pd.DateOffset(months=offset)).date()
        last_day = monthrange(month_start.year, month_start.month)[1]
        for day in (last_day, 15):
            candidate = date(month_start.year, month_start.month, day)
            if candidate <= today and candidate not in candidate_dates:
                candidate_dates.append(candidate)
    candidate_dates.sort(reverse=True)

    def _clean(value):
        return re.sub(r"\\s+", " ", str(value or "")).strip()

    def _expand_row(tr):
        expanded = []
        for cell in tr.find_all(["td", "th"], recursive=False):
            value = _clean(cell.get_text(" ", strip=True))
            try:
                span = max(1, int(cell.get("colspan", 1)))
            except (TypeError, ValueError):
                span = 1
            expanded.extend([value] * span)
        return expanded

    def _number(value):
        text_value = _clean(value).replace(",", "").replace("−", "-").replace("—", "")
        if text_value in {"", "-", "nan", "None"}:
            return np.nan
        return pd.to_numeric(text_value, errors="coerce")

    errors = []
    for report_date in candidate_dates:
        report_url = f"{base_url}FIIInvestSector_{report_date.strftime('%b%d%Y')}.html"
        try:
            response = requests.get(report_url, headers=headers, timeout=20)
            if response.status_code == 404:
                continue
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            report_table = soup.select_one("#dvFortnightly table")
            if report_table is None:
                raise ValueError("NSDL report table #dvFortnightly was not found")
            rows = [_expand_row(tr) for tr in report_table.find_all("tr")]
            if len(rows) < 8:
                raise ValueError("NSDL report table has too few rows")
            width = max(len(row) for row in rows)
            rows = [row + [""] * (width - len(row)) for row in rows]

            # Find the actual Equity / INR Cr column for the latest Net Investment fortnight.
            flow_col = None
            report_period_label = None
            for cidx in range(width):
                top = next((rows[r][cidx] for r in range(min(3, len(rows))) if rows[r][cidx]), "")
                unit = rows[1][cidx].lower() if len(rows) > 1 else ""
                asset = rows[2][cidx].lower() if len(rows) > 2 else ""
                if top.lower().startswith("net investment") and "in inr cr" in unit and asset == "equity":
                    flow_col = cidx
                    report_period_label = top.replace("Net Investment", "").strip()
            if flow_col is None:
                raise ValueError("Could not identify a Net Investment / IN INR Cr. / Equity column")

            sector_col = next((i for i, value in enumerate(rows[3]) if value.lower() == "sectors"), None)
            if sector_col is None:
                raise ValueError("Could not identify the Sectors column")
            data_start = 4
            grand_total_idx = next(
                (i for i in range(data_start, len(rows))
                 if rows[i][sector_col].lower().replace(" ", "") == "grandtotal"),
                None
            )
            if grand_total_idx is None:
                raise ValueError("NSDL Grand Total row not found")

            sector_values = []
            for row in rows[data_start:grand_total_idx]:
                sector_name = row[sector_col].strip()
                value = _number(row[flow_col])
                if sector_name and pd.notna(value):
                    sector_values.append((sector_name, float(value)))
            reported_total = _number(rows[grand_total_idx][flow_col])
            if len(sector_values) < 20 or pd.isna(reported_total):
                raise ValueError("NSDL Equity net-investment column is incomplete")
            calculated_total = sum(value for _, value in sector_values)
            tolerance = max(2.0, abs(float(reported_total)) * 0.0005)
            if abs(calculated_total - float(reported_total)) > tolerance:
                raise ValueError(
                    f"Equity sector rows do not reconcile: calculated {calculated_total:,.0f}, "
                    f"NSDL Grand Total {float(reported_total):,.0f} ₹ crore"
                )

            result = pd.DataFrame(sector_values, columns=[
                "NSDL sector", "FPI net equity investment (₹ crore)"
            ])
            result.attrs["validated_total"] = float(reported_total)
            label = f"{report_date:%d %b %Y} · {report_period_label}"
            return result, label, report_url, None
        except Exception as exc:
            errors.append(f"{report_date:%d %b %Y}: {exc}")

    detail = "; ".join(errors[-3:]) if errors else "No published report found in the latest five months"
    return pd.DataFrame(), "Unavailable", selection_url, detail

def _mfi_volume_confirmation(frame: pd.DataFrame, period: int = 14):
    """Calculate MFI and latest volume versus prior 20-session average from OHLCV."""
    required = {"High", "Low", "Close", "Volume"}
    if frame is None or frame.empty or not required.issubset(set(frame.columns)):
        return {"MFI 14": np.nan, "Volume vs 20D avg": np.nan}
    data = frame[list(required)].apply(pd.to_numeric, errors="coerce").dropna()
    if len(data) < max(period + 2, 21):
        return {"MFI 14": np.nan, "Volume vs 20D avg": np.nan}
    typical = (data["High"] + data["Low"] + data["Close"]) / 3.0
    raw_flow = typical * data["Volume"].clip(lower=0)
    direction = typical.diff()
    positive = raw_flow.where(direction > 0, 0.0).rolling(period, min_periods=period).sum()
    negative = raw_flow.where(direction < 0, 0.0).rolling(period, min_periods=period).sum()
    ratio = positive / negative.replace(0, np.nan)
    mfi = 100 - (100 / (1 + ratio))
    mfi = mfi.mask((negative == 0) & (positive > 0), 100.0)
    mfi_value = float(mfi.iloc[-1]) if pd.notna(mfi.iloc[-1]) else np.nan
    prior_avg = data["Volume"].shift(1).rolling(20, min_periods=20).mean().iloc[-1]
    volume_ratio = float(data["Volume"].iloc[-1] / prior_avg) if pd.notna(prior_avg) and prior_avg > 0 else np.nan
    mfi_signal = ("Strong inflow" if mfi_value >= 60 else "Positive" if mfi_value >= 50 else "Distribution risk" if mfi_value < 40 else "Neutral") if pd.notna(mfi_value) else "Unavailable"
    volume_signal = ("Expansion" if volume_ratio >= 1.5 else "Elevated" if volume_ratio >= 1.2 else "Normal") if pd.notna(volume_ratio) else "Unavailable"
    return {"MFI 14": mfi_value, "Volume vs 20D avg": volume_ratio, "Flow signal": mfi_signal, "Volume signal": volume_signal}

# Shared micro-sector universe used by the Main Dashboard and Sector Leadership & Heatmap pages.
MICRO_SECTORS = {
    "API & CDMO": ("Pharma", ["DIVISLAB.NS","LAURUSLABS.NS","NEULANDLAB.NS","SHILPAMED.NS","SUVENPHAR.NS","SUNPHARMA.NS","CIPLA.NS","LUPIN.NS","AUROPHARMA.NS"]),
    "Gaming": ("Niche", ["NAZARA.NS","ZENTEC.NS","DREAMFOLKS.NS"]),
    "Engineering R&D": ("Technology", ["LTTS.NS","TATAELXSI.NS","KPITTECH.NS","CYIENT.NS"]),
    "Telecom Equipment": ("Industrials", ["TEJASNET.NS","HFCL.NS","STLTECH.NS","ITI.NS"]),
    "Jewellery": ("Consumer", ["TITAN.NS","KALYANKJIL.NS","PNGJL.NS","THANGAMAYL.NS","SENCO.NS"]),
    "Broadcasting": ("Media & Services", ["SUNTV.NS","ZEEL.NS","TVTODAY.NS","NETWORK18.NS","NAZARA.NS","SAREGAMA.NS","DBCORP.NS"]),
    "Brokers": ("Financials", ["ANGELONE.NS","MOTILALOFS.NS","BSE.NS","CDSL.NS","IIFLSEC.NS","GROWW.NS"]),
    "Exchanges & Depositories": ("Financials", ["BSE.NS","CDSL.NS","CAMS.NS","KFINTECH.NS"]),
    "Fintech & Payments": ("Financials", ["PAYTM.NS","POLICYBZR.NS","PBFINTECH.NS","CAMS.NS","KFINTECH.NS"]),
    "Cooling (ACs & Fans)": ("Consumer Durables", ["VOLTAS.NS","BLUESTARCO.NS","AMBER.NS","HAVELLS.NS","CROMPTON.NS"]),
    "Department Stores & Retail": ("Consumer", ["DMART.NS"]),
    "Apparel & Lifestyle": ("Consumer", ["PAGEIND.NS"]),
    "Airlines & Aviation": ("Travel", ["INDIGO.NS"]),
    "Fluorochemicals": ("Chemicals", ["SRF.NS","NAVINFLUOR.NS","FLUOROCHEM.NS","GFL.NS"]),
    "Specialty Chemicals": ("Chemicals", ["AARTIIND.NS","DEEPAKNTR.NS","CLEAN.NS","FINEORG.NS","GALAXYSURF.NS","ANURAS.NS","AETHER.NS","ACUTAAS.NS"]),
    "Agrochemicals": ("Chemicals", ["PIIND.NS","UPL.NS","BAYERCROP.NS","RALLIS.NS","DHANUKA.NS"]),
    "Paints & Coatings": ("Chemicals", ["ASIANPAINT.NS","BERGEPAINT.NS","KANSAINER.NS","INDIGOPNTS.NS"]),
    "Cables & Wires": ("Industrials", ["POLYCAB.NS","KEI.NS","RRKABEL.NS","FINCABLES.NS"]),
    "EMS & Electronics": ("Industrials", ["DIXON.NS","AMBER.NS","KAYNES.NS","SYRMA.NS","AVALON.NS"]),
    "Defence Electronics": ("Defence", ["BEL.NS","BDL.NS","DATAPATTNS.NS","ASTRAMICRO.NS","PARAS.NS"]),
    "Shipbuilding": ("Industrials", ["COCHINSHIP.NS","GRSE.NS","MAZDOCK.NS","SWANENERGY.NS"]),
    "Railway Equipment": ("Industrials", ["TITAGARH.NS","RVNL.NS","TEXRAIL.NS","JWL.NS","RITES.NS"]),
    "Industrial Automation": ("Industrials", ["ABB.NS","SIEMENS.NS","THERMAX.NS","HONAUT.NS","CGPOWER.NS","LT.NS","BHEL.NS"]),
    "Infrastructure & EPC": ("Industrials", ["ADANIENT.NS","IRB.NS","NBCC.NS"]),
    "Power Transformers": ("Power", ["TRANSFORMERS.NS","VOLTAMP.NS","CGPOWER.NS","POWERINDIA.NS","ENRIN.NS"]),
    "Renewable Equipment": ("Power", ["SUZLON.NS","INOXWIND.NS","WAAREEENER.NS","PREMIERENE.NS","KPIGREEN.NS"]),
    "Power Transmission": ("Power", ["KALPATPOWR.NS","KEC.NS","POWERGRID.NS"]),
    "Data Centres": ("Technology", ["ANANTRAJ.NS","NETWEB.NS","E2E.NS","TECHNOE.NS"]),
    "Cybersecurity & IT Services": ("Technology", ["TANLA.NS","KELLTONTEC.NS","ZENSARTECH.NS","CYIENT.NS","LTTS.NS","BBOX.NS"]),
    "IT Services & Consulting": ("Technology", ["TCS.NS","INFY.NS","HCLTECH.NS","WIPRO.NS","TECHM.NS","LTIM.NS","LTM.NS","PERSISTENT.NS","COFORGE.NS","MPHASIS.NS"]),
    "Enterprise Software & Platforms": ("Technology", ["OFSS.NS","TCS.NS","INFY.NS","HCLTECH.NS"]),
    "Digital Platforms": ("Technology", ["INFOEDGE.NS","JUSTDIAL.NS","NAZARA.NS","CARTRADE.NS","INDIAMART.NS"]),
    "Hospitals": ("Healthcare", ["APOLLOHOSP.NS","MAXHEALTH.NS","FORTIS.NS","RAINBOW.NS","KIMS.NS","MEDANTA.NS"]),
    "Diagnostics": ("Healthcare", ["METROPOLIS.NS","LALPATHLAB.NS","VIJAYA.NS","THYROCARE.NS"]),
    "Medical Devices": ("Healthcare", ["POLYMED.NS","CONCORDBIO.NS","YATHARTH.NS","ARTEMISMED.NS","CUPID.NS"]),
    "Domestic Formulations": ("Pharma", ["ALKEM.NS","MANKIND.NS","TORNTPHARM.NS","GLENMARK.NS","AJANTAPHARM.NS","GLAND.NS"]),
    "Biotech & Biosimilars": ("Pharma", ["BIOCON.NS","SYNGENE.NS","DRREDDY.NS","ZYDUSLIFE.NS"]),
    "Diagnostics & Lab Services": ("Healthcare", ["METROPOLIS.NS","LALPATHLAB.NS","VIJAYA.NS","KRSNAA.NS"]),
    "QSR & Food Service": ("Consumer", ["JUBLFOOD.NS","DEVYANI.NS","SAPPHIRE.NS","WESTLIFE.NS"]),
    "Packaged Foods": ("Consumer", ["BRITANNIA.NS","BIKAJI.NS","GODREJAGRO.NS","TATACONSUM.NS","DODLA.NS","NESTLEIND.NS"]),
    "Household & Personal Care": ("Consumer", ["HINDUNILVR.NS","GODREJCP.NS","DABUR.NS","MARICO.NS","COLPAL.NS"]),
    "Sugar & Ethanol": ("Agri", ["BALRAMCHIN.NS","TRIVENI.NS","DWARKESH.NS","EIDPARRY.NS","RENUKA.NS"]),
    "Dairy": ("Consumer", ["HATSUN.NS","DODLA.NS","HERITGFOOD.NS","PARAGMILK.NS"]),
    "Spinning & Yarn": ("Textiles", ["VTL.NS","GOKEX.NS","SANGAMIND.NS","TRIDENT.NS","WELSPUNLIV.NS"]),
    "Technical Textiles": ("Textiles", ["GARFIBRES.NS","SRF.NS","KPRMILL.NS","WELSPUNLIV.NS"]),
    "Footwear": ("Consumer", ["BATAINDIA.NS","CAMPUS.NS","RELAXO.NS","METROBRAND.NS"]),
    "Hotels & Resorts": ("Travel", ["INDHOTEL.NS","LEMONTREE.NS","CHALET.NS","EIHOTEL.NS","ITDC.NS"]),
    "Media & Multiplexes": ("Media & Services", ["PVRINOX.NS","SUNTV.NS","ZEEL.NS","TVTODAY.NS","NETWORK18.NS"]),
    "Steel Pipes & Industrial Materials": ("Industrials", ["WELCORP.NS","GRAPHITE.NS"]),
    "Digital Commerce & Marketplaces": ("Consumer", ["ETERNAL.NS","NYKAA.NS","CARTRADE.NS","URBANCO.NS","TBOTEK.NS"]),
    "Travel Platforms": ("Travel", ["EASEMYTRIP.NS","IXIGO.NS","YATRA.NS","THOMASCOOK.NS"]),
    "Logistics & Warehousing": ("Transport", ["DELHIVERY.NS","TCI.NS","MAHLOG.NS","BLUEDART.NS","ALLCARGO.NS"]),
    "Ports & Marine Logistics": ("Transport", ["ADANIPORTS.NS","JSWINFRA.NS","GPPL.NS","COCHINSHIP.NS","GESHIP.NS"]),
    "Passenger Vehicles": ("Auto", ["M&M.NS","MARUTI.NS","TATAMOTORS.NS","HYUNDAI.NS"]),
    "Two-Wheeler OEMs": ("Auto", ["EICHERMOT.NS","HEROMOTOCO.NS","BAJAJ-AUTO.NS","TVSMOTOR.NS"]),
    "Commercial Vehicles": ("Auto", ["ASHOKLEY.NS"]),
    "Auto Components": ("Auto", ["BHARATFORG.NS","BOSCHLTD.NS","SONACOMS.NS","UNOMINDA.NS","MOTHERSON.NS","MINDACORP.NS","GABRIEL.NS","ASAHIINDIA.NS"]),
    "Tyres": ("Auto", ["MRF.NS","APOLLOTYRE.NS","BALKRISIND.NS","CEATLTD.NS"]),
    "EV Components": ("Auto", ["EXIDEIND.NS","AMARAJABAT.NS","SONACOMS.NS","UNOMINDA.NS","SANSERA.NS","ATHERENERG.NS"]),
    "Two-Wheeler Components": ("Auto", ["ENDURANCE.NS","BOSCHLTD.NS","MOTHERSON.NS","SUPRAJIT.NS"]),
    "Building Materials": ("Construction", ["ASTRAL.NS","SUPREMEIND.NS","FINOLEXIND.NS","PRINCEPIPE.NS"]),
    "Cement & Building Products": ("Construction", ["ULTRACEMCO.NS","SHREECEM.NS","DALBHARAT.NS","JKCEMENT.NS","RAMCOCEM.NS"]),
    "Pipes & Fittings": ("Construction", ["ASTRAL.NS","SUPREMEIND.NS","FINPIPE.NS","JINDALSAW.NS"]),
    "Real Estate Developers": ("Real Estate", ["DLF.NS","GODREJPROP.NS","OBEROIRLTY.NS","PRESTIGE.NS","PHOENIXLTD.NS","LODHA.NS","BRIGADE.NS","SOBHA.NS","MAHLIFE.NS"]),
    "Building Interiors": ("Construction", ["GREENPANEL.NS","CENTURYPLY.NS","GREENPLY.NS","KAJARIACER.NS"]),
    "Private Sector Banks": ("Financials", ["HDFCBANK.NS","ICICIBANK.NS","AXISBANK.NS","KOTAKBANK.NS","INDUSINDBK.NS","FEDERALBNK.NS","IDFCFIRSTB.NS","YESBANK.NS","BANDHANBNK.NS","RBLBANK.NS","KARURVYSYA.NS","CITYUNIONBANK.NS","SOUTHBANK.NS"]),
    "Public Sector Banks": ("Financials", ["SBIN.NS","BANKINDIA.NS","MAHABANK.NS","CANBK.NS","UNIONBANK.NS","PNB.NS","BANKBARODA.NS","INDIANB.NS","UCOBANK.NS","CENTRALBK.NS","IOB.NS"]),
    "NBFCs & Diversified Finance": ("Financials", ["BAJFINANCE.NS","BAJAJFINSV.NS","SHRIRAMFIN.NS","CHOLAFIN.NS","M&MFIN.NS","LTF.NS","PFC.NS","REC.NS","SUNDARMFIN.NS","JIOFIN.NS"]),
    "Housing Finance": ("Financials", ["LICHSGFIN.NS","PNBHOUSING.NS","CANFINHOME.NS","AAVAS.NS","HOMEFIRST.NS","APTUS.NS","BAJAJHFL.NS"]),
    "Gold Loans": ("Financials", ["MUTHOOTFIN.NS","MANAPPURAM.NS"]),
    "Microfinance": ("Financials", ["CREDITACC.NS","SPANDANA.NS","SURYODAY.NS","UGROCAP.NS"]),
    "Small Finance Banks": ("Financials", ["AUBANK.NS","UJJIVANSFB.NS","EQUITASBNK.NS","ESAFSFB.NS"]),
    "Asset Management": ("Financials", ["HDFCAMC.NS","NAM-INDIA.NS","UTIAMC.NS","ABSLAMC.NS"]),
    "Insurance": ("Financials", ["HDFCLIFE.NS","SBILIFE.NS","ICICIPRULI.NS","LICI.NS"]),
    "Capital Market Services": ("Financials", ["CDSL.NS","CAMS.NS","KFINTECH.NS","BSE.NS","MCX.NS"]),
    "Paper & Packaging": ("Materials", ["JKPAPER.NS","TNPL.NS","HUHTAMAKI.NS","PFOCUS.NS"]),
    "Glass & Containers": ("Materials", ["BOROSIL.NS","BORORENEW.NS","HINDWAREAP.NS","AGI.NS"]),
    "Metals Recycling": ("Materials", ["MIDHANI.NS","HINDCOPPER.NS","NATIONALUM.NS","MOIL.NS"]),
    "Mining & Minerals": ("Materials", ["NMDC.NS","COALINDIA.NS","VEDL.NS","HINDZINC.NS","HINDALCO.NS"]),
    "Steel Producers": ("Materials", ["TATASTEEL.NS","JSWSTEEL.NS","JINDALSTEL.NS","SAIL.NS"]),
    "Oil Refining & Marketing": ("Energy", ["RELIANCE.NS","IOC.NS","BPCL.NS","HINDPETRO.NS","MRPL.NS","CHENNPETRO.NS"]),
    "Oilfield Services": ("Energy", ["OIL.NS","ONGC.NS","SEAMECLTD.NS","GTLINFRA.NS"]),
    "City Gas Distribution": ("Energy", ["IGL.NS","MGL.NS","GUJGASLTD.NS","ATGL.NS"]),
    "LPG & Gas Equipment": ("Energy", ["GAIL.NS","PETRONET.NS","GESHIP.NS","GULFPETRO.NS","AEGISVOPAK.NS"]),
    "Water & Waste Management": ("Utilities", ["IONEXCHANG.NS","EMS.NS","VA TECH WABAG.NS","ANTONY.NS"]),
    "Agri Inputs": ("Agri", ["COROMANDEL.NS","CHAMBLFERT.NS","FACT.NS","NFL.NS"]),
    "Seeds & Crop Science": ("Agri", ["KAVVERITEL.NS","PIIND.NS","RALLIS.NS","DHANUKA.NS"]),
    "Fertilizers": ("Agri", ["COROMANDEL.NS","CHAMBLFERT.NS","FACT.NS","RCF.NS","NFL.NS"]),
    "Education Services": ("Services", ["NIITLTD.NS","NIITMTS.NS","VERANDA.NS","APTECHT.NS"]),
    "Staffing & HR Services": ("Services", ["TEAMLEASE.NS","QUESS.NS","NIITMTS.NS"]),
    "Security & Facility Services": ("Services", ["SIS.NS","QUESS.NS","BVCL.NS"]),
    "Hospitals & Wellness": ("Healthcare", ["KIMS.NS","YATHARTH.NS","RAINBOW.NS","ARTEMISMED.NS"]),
    "Specialty Retail": ("Consumer", ["TRENT.NS","V2RETAIL.NS","ABFRL.NS","SHOPERSTOP.NS","VMM.NS"]),
    "Home Furnishings": ("Consumer", ["DREAMFOLKS.NS","WELSPUNLIV.NS","TRIDENT.NS","HINDWAREAP.NS"]),
    "Alcoholic Beverages": ("Consumer", ["UNITDSPR.NS","RADICO.NS","UBL.NS","GLOBUSSPR.NS","ABDL.NS"]),
    "Tobacco & Allied": ("Consumer", ["ITC.NS","GODFRYPHLP.NS","VSTIND.NS"]),
    "Renewable Power Producers": ("Power", ["ADANIGREEN.NS","NTPCGREEN.NS","JSWENERGY.NS","NHPC.NS","SJVN.NS"]),
    "Power Utilities": ("Power", ["NTPC.NS","POWERGRID.NS","TATAPOWER.NS","CESC.NS","TORNTPOWER.NS"]),
    "IT Hardware": ("Technology", ["NETWEB.NS","DIXON.NS","KAYNES.NS","SYRMA.NS"]),
    "Telecom Services": ("Telecom", ["BHARTIARTL.NS","IDEA.NS","INDUSTOWER.NS","TATACOMM.NS"]),
    "Financial Technology": ("Financials", ["PAYTM.NS","POLICYBZR.NS","PBFINTECH.NS","ANGELONE.NS"]),
     "Wealth Management": ("Financials", ["360ONE.NS","ANANDRATHI.NS"]),
     "Healthcare Services": ("Healthcare", ["SAGILITY.NS"]),
}

# Canonical primary microsectors are the single source of truth for every dashboard consumer.
try:
    (
        CANONICAL_MICROSECTOR_BASKETS,
        CANONICAL_MICROSECTOR_METADATA,
        CANONICAL_MICROSECTOR_MASTER,
    ) = load_canonical_microsectors()
    MICRO_SECTORS = CANONICAL_MICROSECTOR_BASKETS
    CANONICAL_MICROSECTOR_SYMBOL_MAP = canonical_microsector_lookup()
    CANONICAL_MICROSECTOR_LOAD_ERROR = None
except Exception as _canonical_basket_error:
    CANONICAL_MICROSECTOR_BASKETS = {}
    CANONICAL_MICROSECTOR_METADATA = {}
    CANONICAL_MICROSECTOR_MASTER = pd.DataFrame()
    CANONICAL_MICROSECTOR_SYMBOL_MAP = {}
    CANONICAL_MICROSECTOR_LOAD_ERROR = str(_canonical_basket_error)
    MICRO_SECTORS = {}

with st.sidebar:
    st.header("Dashboard controls")
    active_page = st.radio(
        "Navigate",
        [
            "Main Dashboard",
            "Stock Selection Engine",
            "News Intelligence",
            "Breakout Scanners",
            "Stage 2 B1 Fundamentals",
            "Sector Leadership & Heatmap",
            "Historical Returns",
            "Research Tools",
        ],
        index=0,
        key="mit_page_navigation",
    )
    st.divider()
    period = st.selectbox("Historical lookback", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=2)
    interval = st.selectbox("Intraday bar interval", ["5m", "15m", "30m", "60m"], index=0)
    st.caption("Intraday Yahoo Finance history is limited by the upstream source. If it is unavailable, the app will show an error instead of substituting sample values.")
    refresh = st.button("↻ Refresh ALL data now", use_container_width=True, help="Clears Streamlit data caches and reruns every dashboard data fetch.")
    if refresh:
        st.cache_data.clear()
        # Clear session-held scan tables as well as Streamlit's function caches.
        # Otherwise a global refresh can rerun the page while still rendering old
        # NSE 500 / breakout / turnaround results from session_state.
        for _key in (
            "nse500_rs_stage_results", "nse500_rs_stage_sectors",
            "nse500_rs_stage_industries", "nse500_rs_stage_time",
            "nse500_rs_stage_epoch", "nse500_rs_stage_counts",
            "nse500_rs_stage_weeks", "nse500_rs_stage_price_date",
            "nse500_rs_stage_last_error",
            "explosive_breakout_scan_data", "explosive_breakout_scan_time",
            "explosive_breakout_scan_epoch", "explosive_breakout_scan_version",
            "auto_turnaround_scan_results", "auto_turnaround_scan_time",
            "auto_turnaround_scan_warning",
        ):
            st.session_state.pop(_key, None)
        st.rerun()
    auto_refresh_enabled = st.checkbox("Automatic refresh", value=True, key="market_auto_refresh_enabled", help="Refreshes the dashboard every 5 minutes by default. Some upstream sources may still publish delayed data.")
    if auto_refresh_enabled:
        auto_refresh_minutes = st.selectbox("Refresh interval", [1, 5, 10, 15, 30], index=1, format_func=lambda n: f"Every {n} minutes", key="market_auto_refresh_minutes")
        # Keep the interval selector visible, but do not trigger a rerun from
        # inside a fragment: doing so immediately reruns the full script and can
        # leave the app stuck on a blank page. Manual refresh remains available.
        st.caption("Automatic refresh is temporarily paused while the refresh mechanism is corrected. Use “Refresh ALL data now” for a safe refresh.")
    else:
        st.caption("Automatic refresh is off. Use Refresh market data for a manual refresh.")
    st.divider()
    st.markdown("**Public source links**")
    st.markdown("- [NSE reports](https://www.nseindia.com/all-reports)")
    st.markdown("- [Nifty Indices historical data](https://www.niftyindices.com/reports/historical-data)")
    st.markdown("- [NSE FII/DII reports](https://www.nseindia.com/reports/fii-dii)")
    st.markdown("- [RBI](https://www.rbi.org.in/)")
    st.markdown("- [TradingView widgets](https://www.tradingview.com/widget/)")
    st.markdown("- [Yahoo Finance data coverage/delays](https://help.yahoo.com/kb/SLN2310.html)")



# FYERS read-only market-data connection. Credentials must live in Streamlit Cloud Secrets.
def fyers_credentials():
    try:
        app_id = str(st.secrets["FYERS_APP_ID"]).strip()
        app_secret = str(st.secrets["FYERS_APP_SECRET"]).strip()
        redirect_uri = str(st.secrets["FYERS_REDIRECT_URI"]).strip()
        if app_id and app_secret and redirect_uri:
            return app_id, app_secret, redirect_uri
    except Exception:
        pass
    return None

def fyers_make_state(app_secret: str) -> str:
    issued = str(int(time.time()))
    nonce = secrets.token_urlsafe(18)
    message = f"{issued}.{nonce}"
    signature = hmac.new(app_secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{message}.{signature}"

def fyers_check_state(app_secret: str, state: str) -> bool:
    try:
        issued, nonce, signature = state.split(".", 2)
        message = f"{issued}.{nonce}"
        expected = hmac.new(app_secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()
        return abs(int(time.time()) - int(issued)) <= 600 and hmac.compare_digest(signature, expected)
    except Exception:
        return False

def fyers_login_url(app_id: str, redirect_uri: str, state: str) -> str:
    params = {
        "client_id": app_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "state": state,
    }
    return "https://api-t1.fyers.in/api/v3/generate-authcode?" + urlencode(params)

@st.cache_resource
def fyers_token_vault():
    """Process-wide in-memory token cache shared by Streamlit sessions."""
    return {}

def fyers_access_expiry_iso():
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    cutoff = now.replace(hour=6, minute=30, second=0, microsecond=0)
    if now >= cutoff:
        cutoff = cutoff + pd.Timedelta(days=1)
    return cutoff.isoformat()

def fyers_exchange_auth_code(app_id: str, app_secret: str, auth_code: str):
    app_hash = hashlib.sha256(f"{app_id}:{app_secret}".encode("utf-8")).hexdigest()
    try:
        response = requests.post(
            "https://api-t1.fyers.in/api/v3/validate-authcode",
            json={"grant_type": "authorization_code", "appIdHash": app_hash, "code": auth_code},
            timeout=20,
        )
        payload = response.json()
        if response.ok and payload.get("s") == "ok" and payload.get("access_token"):
            return payload["access_token"], payload.get("refresh_token"), None
        return None, None, str(payload.get("message", "FYERS did not return an access token."))
    except Exception as exc:
        return None, None, f"FYERS authentication request failed: {exc.__class__.__name__}"

def fyers_refresh_access_token(app_id: str, app_secret: str, refresh_token: str, pin: str):
    app_hash = hashlib.sha256(f"{app_id}:{app_secret}".encode("utf-8")).hexdigest()
    try:
        response = requests.post(
            "https://api-t1.fyers.in/api/v3/validate-refresh-token",
            json={"grant_type": "refresh_token", "appIdHash": app_hash, "refresh_token": refresh_token, "pin": pin},
            timeout=20,
        )
        payload = response.json()
        if response.ok and payload.get("s") == "ok" and payload.get("access_token"):
            return payload["access_token"], None
        return None, str(payload.get("message") or payload.get("messageCode") or "FYERS could not refresh the access token.")
    except Exception as exc:
        return None, f"FYERS token refresh failed: {exc.__class__.__name__}"


@st.cache_data(ttl=86400, show_spinner=False)
def fyers_nse_equity_symbols():
    """Load FYERS' public NSE capital-market symbol master; return verified equity symbols only."""
    try:
        response = requests.get("https://public.fyers.in/sym_details/NSE_CM_sym_master.json", timeout=20)
        response.raise_for_status()
        payload = response.json()
        symbols = []
        if isinstance(payload, dict):
            for symbol, details in payload.items():
                if not isinstance(symbol, str) or not symbol.startswith("NSE:") or not symbol.endswith("-EQ"):
                    continue
                name = ""
                if isinstance(details, dict):
                    name = str(details.get("description") or details.get("short_name") or details.get("symbol") or "")
                symbols.append((symbol, name))
        return sorted(set(symbols), key=lambda row: (row[1].upper(), row[0])), None
    except Exception as exc:
        return [], f"Symbol master unavailable ({exc.__class__.__name__})."

def fyers_history(app_id: str, access_token: str, symbol: str, resolution: str, days: int):
    date_to = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    date_from = date_to - pd.Timedelta(days=days)
    try:
        response = requests.get(
            "https://api-t1.fyers.in/data/history",
            params={"symbol": symbol, "resolution": resolution, "date_format": "1",
                    "range_from": str(date_from), "range_to": str(date_to), "cont_flag": "1"},
            headers={"Authorization": f"{app_id}:{access_token}"},
            timeout=25,
        )
        payload = response.json()
        if not response.ok or payload.get("s") != "ok":
            return pd.DataFrame(), str(payload.get("message", "FYERS historical candle request failed."))
        candles = payload.get("candles") or []
        if not candles:
            return pd.DataFrame(), "FYERS returned no candles for this symbol and interval."
        frame = pd.DataFrame(candles, columns=["Epoch", "Open", "High", "Low", "Close", "Volume"][:len(candles[0])])
        frame["Date"] = pd.to_datetime(frame["Epoch"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col in frame:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        return frame.dropna(subset=["Date", "Close"]).sort_values("Date"), None
    except Exception as exc:
        return pd.DataFrame(), f"FYERS historical request failed ({exc.__class__.__name__})."

def fyers_live_quotes(app_id: str, access_token: str, symbols: list[str]):
    try:
        response = requests.get(
            "https://api-t1.fyers.in/data/quotes",
            params={"symbols": ",".join(symbols)},
            headers={"Authorization": f"{app_id}:{access_token}"},
            timeout=15,
        )
        payload = response.json()
        if response.ok and payload.get("s") == "ok":
            return payload.get("d", []), None
        return [], str(payload.get("message", "FYERS quote request failed."))
    except Exception as exc:
        return [], f"FYERS quote request failed: {exc.__class__.__name__}"


def fyers_fundamental_probe(app_id: str, access_token: str, selected_symbol: str):
    """Inspect FYERS screener fields and test whether the selected stock appears in a fundamentals screen."""
    headers = {"Authorization": f"{app_id}:{access_token}"}
    base_url = "https://api-t1.fyers.in/api/v3/screeners"
    try:
        config_response = requests.get(f"{base_url}/config", headers=headers, timeout=15)
        config_payload = config_response.json()
        if config_response.status_code != 200 or config_payload.get("s") != "ok":
            message = config_payload.get("message") or config_payload.get("code") or config_payload.get("messageCode") or "No error message returned"
            error_code = config_payload.get("code", config_payload.get("messageCode", "not provided"))
            return {
                "ok": False,
                "message": (
                    f"FYERS Screeners config failed (HTTP {config_response.status_code}; "
                    f"API code: {error_code}). Details: {message}. "
                    "Check that the connected FYERS session belongs to the configured FYERS_APP_ID "
                    "and that Screeners API access is enabled for this app."
                ),
            }
        data = config_payload.get("data") or {}
        columns = data.get("columns") or []
        metric_terms = ("p/e", "pe ", "price earnings", "debt/equity", "debt to equity", "peg", "roe", "roce", "return on equity", "return on capital", "industry p/e")
        candidate_columns = []
        for col in columns:
            name = str(col.get("name", "")).strip()
            category = str(col.get("category", "")).strip().lower()
            normalized_name = name.lower()
            if any(term in normalized_name for term in metric_terms) or category in {
                "valuation ratios", "margin & profitability", "solvency & liquidity"
            }:
                col_id = col.get("id")
                if col_id and col_id not in [item["id"] for item in candidate_columns]:
                    candidate_columns.append({"id": col_id, "name": name, "category": category})
        fields = ",".join(item["id"] for item in candidate_columns[:9])
        screeners = [
            item for item in (data.get("screeners") or [])
            if "fundamental" in str(item.get("category", "")).lower()
            or "valuation" in str(item.get("name", "")).lower()
            or "profitability" in str(item.get("name", "")).lower()
        ]
        target = selected_symbol.replace("NSE:", "").replace("-EQ", "").replace(".NS", "").strip().upper()
        checked = []
        for screener in screeners[:5]:
            screener_id = screener.get("id")
            if not screener_id:
                continue
            params = {"screener": screener_id}
            if fields:
                params["fields"] = fields
            params["universe"] = "iw010"
            response = requests.get(f"{base_url}/query", params=params, headers=headers, timeout=15)
            payload = response.json()
            if response.status_code != 200 or payload.get("s") != "ok":
                error_code = payload.get("code", payload.get("messageCode", "not provided"))
                error_message = payload.get("message") or payload.get("code") or payload.get("messageCode") or "No error message returned"
                checked.append({
                    "name": screener.get("name", screener_id),
                    "error": f"HTTP {response.status_code}; API code {error_code}: {error_message}",
                })
                continue
            result = payload.get("data") or {}
            result_headers = result.get("header") or []
            result_body = result.get("body") or []
            symbol_index = next((i for i, item in enumerate(result_headers) if str(item.get("id", "")).lower() in {"symbolticker", "symbol"}), 0)
            for row in result_body:
                if len(row) <= symbol_index:
                    continue
                returned_symbol = str(row[symbol_index]).replace("NSE:", "").replace("-EQ", "").upper()
                if returned_symbol == target:
                    values = []
                    for index, column in enumerate(result_headers):
                        if index < len(row):
                            values.append({"Field": column.get("name", column.get("id", f"Field {index+1}")), "Value": row[index]})
                    return {
                        "ok": True, "message": "Selected stock found in a FYERS fundamentals screener.",
                        "screener": screener.get("name", screener_id), "values": values,
                        "columns": candidate_columns, "checked": checked,
                    }
            checked.append({"name": screener.get("name", screener_id), "matches": len(result_body)})
        return {
            "ok": True,
            "message": "FYERS configuration loaded, but the selected stock was not found in the first five relevant fundamentals screeners checked. This does not prove the stock's ratios are unavailable.",
            "columns": candidate_columns, "checked": checked,
        }
    except Exception as exc:
        return {"ok": False, "message": f"FYERS screener test failed: {exc.__class__.__name__}"}


def fyers_option_chain(app_id: str, access_token: str, symbol: str, strikecount: int = 10, expiry_timestamp: str = ""):
    """Fetch an authentic FYERS option-chain snapshot; never substitute sample data."""
    try:
        params = {"symbol": symbol, "strikecount": str(strikecount), "greeks": "1"}
        if expiry_timestamp:
            params["timestamp"] = str(expiry_timestamp)
        response = requests.get(
            "https://api-t1.fyers.in/data/options-chain-v3",
            params=params,
            headers={"Authorization": f"{app_id}:{access_token}"},
            timeout=20,
        )
        payload = response.json()
        if not response.ok:
            return {}, str(payload.get("message") or payload.get("messageCode") or f"HTTP {response.status_code}")
        if payload.get("s") == "error":
            return {}, str(payload.get("message") or payload.get("messageCode") or "FYERS rejected the option-chain request.")
        data = payload.get("data", payload)
        if not isinstance(data, dict) or not data.get("optionsChain"):
            return {}, str(payload.get("message") or "FYERS returned no option-chain rows for this symbol/expiry.")
        return data, None
    except Exception as exc:
        return {}, f"FYERS option-chain request failed: {exc.__class__.__name__}"

with st.sidebar:
    st.divider()
    st.subheader("FYERS live data")
    fyers_config = fyers_credentials()
    token_vault = fyers_token_vault()
    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    # Clear expired session tokens so the refresh-token path is offered instead of a stale "connected" state.
    if st.session_state.get("fyers_access_token"):
        try:
            session_expiry = datetime.fromisoformat(token_vault.get("access_expires_at", ""))
            if now_ist >= session_expiry:
                st.session_state.pop("fyers_access_token", None)
        except Exception:
            # Older session tokens without expiry metadata are not trusted indefinitely.
            st.session_state.pop("fyers_access_token", None)
    # Restore the process-wide token into a new browser/session when it is still valid.
    if not st.session_state.get("fyers_access_token") and token_vault.get("access_token"):
        try:
            token_expiry = datetime.fromisoformat(token_vault.get("access_expires_at", ""))
            if now_ist < token_expiry:
                st.session_state["fyers_access_token"] = token_vault["access_token"]
                st.session_state["fyers_connected_at"] = token_vault.get("connected_at", now_ist.isoformat())
        except Exception:
            pass
    if not fyers_config:
        st.warning("Add FYERS_APP_ID, FYERS_APP_SECRET and FYERS_REDIRECT_URI in Streamlit Cloud Secrets to enable the connection.")
    else:
        fyers_app_id, fyers_app_secret, fyers_redirect_uri = fyers_config
        active_token = st.session_state.get("fyers_access_token")
        if active_token:
            st.success("FYERS connected · shared across app sessions until daily token expiry.")
            if st.button("Disconnect FYERS session", use_container_width=True):
                st.session_state.pop("fyers_access_token", None)
                st.session_state.pop("fyers_connected_at", None)
                token_vault.clear()
                st.rerun()
        elif token_vault.get("refresh_token"):
            st.info("Your access token has expired. Refresh it here without repeating the full FYERS login, if the refresh token is still valid.")
            fyers_pin = st.text_input("FYERS PIN (used only for refresh)", type="password", key="fyers_refresh_pin")
            if st.button("Refresh FYERS session", use_container_width=True, disabled=not fyers_pin):
                with st.spinner("Refreshing FYERS access token…"):
                    refreshed_token, refresh_error = fyers_refresh_access_token(fyers_app_id, fyers_app_secret, token_vault["refresh_token"], fyers_pin)
                if refreshed_token:
                    token_vault["access_token"] = refreshed_token
                    token_vault["access_expires_at"] = fyers_access_expiry_iso()
                    st.session_state["fyers_access_token"] = refreshed_token
                    st.session_state["fyers_connected_at"] = now_ist.isoformat()
                    st.session_state.pop("fyers_refresh_pin", None)
                    st.success("FYERS session refreshed.")
                    st.rerun()
                else:
                    st.error(f"Token refresh failed: {refresh_error}. Reconnect using the full FYERS login below.")
            # Always keep a full-login option visible when a refresh token exists but no longer works.
            st.link_button(
                "Log in to FYERS",
                fyers_login_url(fyers_app_id, fyers_redirect_uri, fyers_make_state(fyers_app_secret)),
                use_container_width=True,
            )
            st.caption("Use full FYERS login if session refresh fails. Access tokens expire daily at 6:30 AM.")
        else:
            st.link_button(
                "Log in to FYERS",
                fyers_login_url(fyers_app_id, fyers_redirect_uri, fyers_make_state(fyers_app_secret)),
                use_container_width=True,
            )
            st.caption("The token is shared across app sessions in memory. FYERS access tokens expire daily at 6:30 AM; a server restart or expired refresh token may require reconnecting.")



# Handle the redirect from FYERS after user authorization.
if "auth_code" in st.query_params:
    fyers_config = fyers_credentials()
    returned_state = st.query_params.get("state", "")
    auth_code = st.query_params.get("auth_code", "")
    if not fyers_config:
        st.error("FYERS credentials are not configured in Streamlit Secrets.")
    elif not returned_state or not fyers_check_state(fyers_config[1], returned_state):
        st.error("FYERS login state could not be verified or has expired. Please click Connect FYERS account and try again.")
    elif auth_code:
        with st.spinner("Completing FYERS authorization..."):
            token, refresh_token, token_error = fyers_exchange_auth_code(fyers_config[0], fyers_config[1], auth_code)
        if token:
            connected_at = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat()
            token_vault = fyers_token_vault()
            token_vault["access_token"] = token
            token_vault["refresh_token"] = refresh_token
            token_vault["access_expires_at"] = fyers_access_expiry_iso()
            token_vault["connected_at"] = connected_at
            st.session_state["fyers_access_token"] = token
            st.session_state["fyers_connected_at"] = connected_at
            st.query_params.clear()
            st.success("FYERS connected. Token is shared across app sessions in memory; refresh token is cached only for this server process.")
            st.rerun()
        else:
            st.error(f"FYERS authorization was not completed: {token_error}")
            st.query_params.clear()
    else:
        st.error("FYERS returned without an authorization code. Please retry the connection.")
        st.query_params.clear()

# Keep one FYERS quote snapshot as the single source for both the table and benchmark headline cards.
FYERS_BENCHMARK_SYMBOLS = {
    "NIFTY 50": "NSE:NIFTY50-INDEX",
    "BANK NIFTY": "NSE:NIFTYBANK-INDEX",
    "India VIX": "NSE:INDIAVIX-INDEX",
}
FYERS_QUOTE_SYMBOLS = list(FYERS_BENCHMARK_SYMBOLS.values()) + [
    "NSE:RELIANCE-EQ", "NSE:HDFCBANK-EQ", "NSE:INFY-EQ"
]

def save_fyers_quote_snapshot(quote_rows):
    quote_map = {}
    normalized = []
    for item in quote_rows:
        values = item.get("v") or {}
        symbol = str(item.get("n", values.get("symbol", ""))).strip()
        quote_map[symbol] = {
            "Last price": values.get("lp"),
            "Change": values.get("ch"),
            "Change %": values.get("chp"),
        }
        normalized.append({
            "Symbol": symbol or "Unknown",
            "Last price": values.get("lp"),
            "Change": values.get("ch"),
            "Change %": values.get("chp"),
            "Open": values.get("open_price"),
            "High": values.get("high_price"),
            "Low": values.get("low_price"),
            "Previous close": values.get("prev_close_price"),
            "Volume": values.get("volume"),
        })
    st.session_state["fyers_quote_snapshot"] = quote_map
    st.session_state["fyers_quote_snapshot_rows"] = normalized
    st.session_state["fyers_quote_snapshot_at"] = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M:%S IST")

# Automatically fetch the shared quote snapshot on each dashboard run when FYERS is connected.
@st.cache_data(ttl=10, show_spinner=False)
def get_fyers_dashboard_quotes(app_id: str, access_token: str):
    return fyers_live_quotes(app_id, access_token, FYERS_QUOTE_SYMBOLS)

fyers_config = fyers_credentials()
fyers_active_token = st.session_state.get("fyers_access_token")
if fyers_config and fyers_active_token:
    auto_quote_rows, auto_quote_error = get_fyers_dashboard_quotes(fyers_config[0], fyers_active_token)
    if auto_quote_rows and not auto_quote_error:
        save_fyers_quote_snapshot(auto_quote_rows)
        st.session_state.pop("fyers_quote_error", None)
    else:
        st.session_state.pop("fyers_quote_snapshot", None)
        st.session_state.pop("fyers_quote_snapshot_rows", None)
        st.session_state.pop("fyers_quote_snapshot_at", None)
        st.session_state["fyers_quote_error"] = auto_quote_error or "FYERS returned no quote rows."
else:
    st.session_state.pop("fyers_quote_error", None)

with st.expander("FYERS live market snapshot · optional", expanded=False):
    fyers_config = fyers_credentials()
    fyers_active_token = st.session_state.get("fyers_access_token")
    if fyers_config and fyers_active_token:
        fyers_app_id = fyers_config[0]
        if st.button("Fetch FYERS live quotes", key="fyers_fetch_quotes"):
            quote_rows, quote_error = get_fyers_dashboard_quotes(fyers_app_id, fyers_active_token)
            if quote_error or not quote_rows:
                st.session_state.pop("fyers_quote_snapshot", None)
                st.session_state.pop("fyers_quote_snapshot_rows", None)
                st.session_state.pop("fyers_quote_snapshot_at", None)
                if quote_error:
                    st.warning(f"FYERS quote data unavailable: {quote_error}")
                else:
                    st.warning("FYERS returned no quote rows. Benchmark headline cards will show unavailable.")
            else:
                save_fyers_quote_snapshot(quote_rows)
                st.session_state.pop("fyers_quote_error", None)
    elif not fyers_config:
        st.info("Configure FYERS_APP_ID, FYERS_APP_SECRET and FYERS_REDIRECT_URI in Streamlit Secrets to enable live quotes.")
    else:
        st.info("FYERS is not connected in this app session. Connect or reconnect FYERS, then fetch quotes to update the benchmark headline cards.")

    saved_quotes = st.session_state.get("fyers_quote_snapshot", {})
    if saved_quotes:
        saved_rows = st.session_state.get("fyers_quote_snapshot_rows", [])
        st.dataframe(pd.DataFrame(saved_rows), use_container_width=True, hide_index=True)
        st.caption("Same FYERS snapshot used by NIFTY 50, BANK NIFTY and India VIX headline cards · Fetched at " +
                   str(st.session_state.get("fyers_quote_snapshot_at", "time unavailable")))



@st.cache_data(ttl=300, show_spinner=False)
def get_oilprice_brent_quote() -> tuple[pd.DataFrame, str | None]:
    """Fetch Brent price and daily move from OilPrice.com's public oil-price table.
    Quotes may be delayed; the retrieval timestamp is not represented as an exchange timestamp.
    """
    url = "https://oilprice.com/oil-price-charts/"
    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; MarketIntelligenceTerminal/1.0)", "Accept": "text/html"},
            timeout=15,
        )
        response.raise_for_status()
        tables = pd.read_html(response.text)
        price = change = pct = None
        for table in tables:
            if table.empty:
                continue
            table = table.copy()
            if isinstance(table.columns, pd.MultiIndex):
                table.columns = [" ".join(str(part) for part in col if str(part) != "nan").strip() for col in table.columns]
            for _, row in table.iterrows():
                values = [str(v).strip() for v in row.tolist()]
                if not values or not any(re.search(r"\bBrent Crude\b", v, re.I) for v in values[:2]):
                    continue
                # OilPrice tables typically expose: instrument, last, change, % change, last updated.
                numeric = []
                for value in values[1:]:
                    cleaned = value.replace(",", "").replace("$", "").replace("%", "").strip()
                    match = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
                    if match:
                        numeric.append(float(match.group(0)))
                if len(numeric) >= 3:
                    price, change, pct = numeric[0], numeric[1], numeric[2]
                    break
            if price is not None:
                break
        if price is None or change is None or pct is None or price <= 0:
            return pd.DataFrame(), "OilPrice.com page did not expose a parsable Brent price, change and percentage."
        stamp = datetime.now(ZoneInfo("Asia/Kolkata"))
        previous_close = price - change
        if previous_close <= 0:
            return pd.DataFrame(), "OilPrice.com returned an invalid Brent previous-close calculation."
        frame = pd.DataFrame([
            {"Date": stamp - pd.Timedelta(days=1), "Open": previous_close, "High": previous_close, "Low": previous_close, "Close": previous_close, "Volume": np.nan, "Source": "OilPrice.com", "DailyChange": change, "DailyChangePct": pct},
            {"Date": stamp, "Open": price, "High": price, "Low": price, "Close": price, "Volume": np.nan, "Source": "OilPrice.com", "DailyChange": change, "DailyChangePct": pct},
        ])
        return frame, None
    except Exception as exc:
        return pd.DataFrame(), f"OilPrice.com Brent fetch failed ({type(exc).__name__})."


@st.cache_data(ttl=300, show_spinner=False)
def get_tradingeconomics_brent_quote() -> tuple[pd.DataFrame, str | None]:
    """Read Trading Economics' public Brent page as a fallback reference quote.
    This is a CFD-based market reference, not an official Brent futures settlement.
    """
    url = "https://tradingeconomics.com/commodity/brent-crude-oil"
    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; MarketIntelligenceTerminal/1.0)", "Accept": "text/html"},
            timeout=15,
        )
        if not response.ok:
            return pd.DataFrame(), f"Trading Economics Brent page unavailable (HTTP {response.status_code})."
        tables = pd.read_html(response.text)
        price = change = None
        for table in tables:
            if table.empty:
                continue
            for _, row in table.iterrows():
                values = [str(v).strip() for v in row.tolist()]
                if not values or not any(re.search(r"\bBrent\b", v, re.I) for v in values[:2]):
                    continue
                numeric = []
                for value in values[1:]:
                    cleaned = value.replace(",", "").replace("%", "").strip()
                    try:
                        numeric.append(float(cleaned))
                    except Exception:
                        continue
                if len(numeric) >= 2 and numeric[0] > 0:
                    price, change = numeric[0], numeric[1]
                    break
            if price is not None:
                break
        if price is None or change is None:
            return pd.DataFrame(), "Trading Economics page did not expose a parsable Brent price/change."
        # The page summary gives the date of its latest daily observation; never pretend it is intraday.
        html_text = re.sub(r"<[^>]+>", " ", response.text)
        html_text = re.sub(r"\s+", " ", html_text)
        date_match = re.search(r"Brent rose to [0-9,.]+ USD/Bbl on ([A-Za-z]+ \d{1,2}, \d{4})", html_text, re.I)
        if date_match:
            stamp = pd.to_datetime(date_match.group(1), errors="coerce")
        else:
            return pd.DataFrame(), "Trading Economics page did not provide a reliable observation date."
        if pd.isna(stamp):
            return pd.DataFrame(), "Trading Economics Brent observation date could not be parsed."
        previous_close = float(price) - float(change)
        if previous_close <= 0:
            return pd.DataFrame(), "Trading Economics Brent quote returned an invalid previous-close calculation."
        daily_change_pct = float(change) / previous_close * 100
        frame = pd.DataFrame([
            {"Date": stamp - pd.Timedelta(days=1), "Open": previous_close, "High": previous_close, "Low": previous_close, "Close": previous_close, "Volume": np.nan, "Source": "Trading Economics", "DailyChange": float(change), "DailyChangePct": daily_change_pct},
            {"Date": stamp, "Open": price, "High": price, "Low": price, "Close": float(price), "Volume": np.nan, "Source": "Trading Economics", "DailyChange": float(change), "DailyChangePct": daily_change_pct},
        ])
        return frame, None
    except Exception as exc:
        return pd.DataFrame(), f"Trading Economics Brent fetch failed ({type(exc).__name__})."


@st.cache_data(ttl=21600, show_spinner=False)
def get_eia_brent_spot() -> tuple[pd.DataFrame, str | None]:
    """Fetch official EIA daily Europe Brent spot prices (not futures) via EIA API."""
    try:
        url = "https://api.eia.gov/v2/petroleum/pri/spt/data/"
        params = {
            "api_key": "DEMO_KEY",
            "frequency": "daily",
            "data[0]": "value",
            "facets[series][]": "RBRTE",
            "sort[0][column]": "period",
            "sort[0][direction]": "desc",
            "length": "30",
        }
        response = requests.get(url, params=params, timeout=15, headers={"User-Agent": "MarketIntelligenceTerminal/1.0"})
        response.raise_for_status()
        rows = response.json().get("response", {}).get("data", [])
        if not rows:
            return pd.DataFrame(), "EIA returned no daily Brent spot observations."
        frame = pd.DataFrame(rows)
        frame["Date"] = pd.to_datetime(frame["period"], errors="coerce")
        frame["Close"] = pd.to_numeric(frame["value"], errors="coerce")
        frame = frame.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last")
        if frame.empty:
            return pd.DataFrame(), "EIA Brent data contained no valid dated prices."
        frame["Open"] = frame["Close"]
        frame["High"] = frame["Close"]
        frame["Low"] = frame["Close"]
        frame["Volume"] = np.nan
        frame["Date"] = frame["Date"].dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata")
        frame["Source"] = "EIA"
        return frame[["Date", "Open", "High", "Low", "Close", "Volume", "Source"]].reset_index(drop=True), None
    except Exception as exc:
        return pd.DataFrame(), f"EIA Brent fetch failed: {type(exc).__name__}: {str(exc)[:180]}"


def _yahoo_chart_history(ticker: str, period: str, interval: str) -> tuple[pd.DataFrame, str | None]:
    """Direct Yahoo chart endpoint fallback; returns only source-provided candles."""
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        response = requests.get(
            url,
            params={"range": period, "interval": interval, "events": "history"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=12,
        )
        response.raise_for_status()
        payload = response.json().get("chart", {})
        if payload.get("error"):
            return pd.DataFrame(), "Yahoo chart endpoint returned a source error."
        result = (payload.get("result") or [None])[0]
        if not result:
            return pd.DataFrame(), "Yahoo chart endpoint returned no result."
        timestamps = result.get("timestamp") or []
        quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
        if not timestamps:
            return pd.DataFrame(), "Yahoo chart endpoint returned no candles."
        frame = pd.DataFrame({"Date": pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("Asia/Kolkata")})
        for source_col, target_col in (("open", "Open"), ("high", "High"), ("low", "Low"), ("close", "Close"), ("volume", "Volume")):
            values = quote.get(source_col)
            if values is not None:
                frame[target_col] = values
        frame["Source"] = "Yahoo chart API"
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col in frame:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame = frame.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last")
        return frame.reset_index(drop=True), None
    except Exception as exc:
        return pd.DataFrame(), f"Yahoo chart fallback failed: {type(exc).__name__}"


@st.cache_data(ttl=120, show_spinner=False)
def get_history(ticker: str, period: str, interval: str) -> tuple[pd.DataFrame, str | None]:
    """Fetch Yahoo history and use the direct chart endpoint if it has a newer candle."""
    yf_error = None
    try:
        data = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False, actions=False, raise_errors=True)
        if data is not None and not data.empty:
            data = data.reset_index()
            date_col = "Datetime" if "Datetime" in data.columns else "Date"
            data = data.rename(columns={date_col: "Date"})
            data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
            if data["Date"].dt.tz is None:
                data["Date"] = data["Date"].dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata")
            else:
                data["Date"] = data["Date"].dt.tz_convert("Asia/Kolkata")
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                if col in data:
                    data[col] = pd.to_numeric(data[col], errors="coerce")
            data = data.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last")
            data["Source"] = "yfinance"
        else:
            data = pd.DataFrame()
            yf_error = "yfinance returned no rows."
    except Exception as exc:
        data = pd.DataFrame()
        yf_error = f"yfinance failed: {type(exc).__name__}"
    fallback, fallback_error = _yahoo_chart_history(ticker, period, interval)
    if not fallback.empty and (data.empty or fallback["Date"].max() > data["Date"].max()):
        return fallback, None
    if not data.empty:
        return data.reset_index(drop=True), None
    return pd.DataFrame(), yf_error or fallback_error or "Both Yahoo history routes returned no data."

def get_main_index_history(ticker: str, period: str, interval: str, fyers_symbol: str | None = None) -> tuple[pd.DataFrame, str | None]:
    """Use FYERS daily index candles only when they validate against Yahoo; otherwise retain Yahoo unchanged."""
    yahoo_frame, yahoo_error = get_history(ticker, period, interval)
    if not fyers_symbol or interval != "1d":
        return yahoo_frame, yahoo_error

    config = fyers_credentials()
    access_token = st.session_state.get("fyers_access_token")
    if not config or not access_token:
        return yahoo_frame, yahoo_error

    period_days = {"1mo": 45, "3mo": 110, "6mo": 210, "1y": 400, "2y": 770, "5y": 1900}
    fyers_frame, fyers_error = fyers_history(config[0], access_token, fyers_symbol, "D", period_days.get(period, 210))
    if fyers_frame.empty:
        return yahoo_frame, yahoo_error

    required = {"Date", "Open", "High", "Low", "Close"}
    if not required.issubset(fyers_frame.columns):
        return yahoo_frame, yahoo_error

    candidate = fyers_frame.copy()
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        if column in candidate:
            candidate[column] = pd.to_numeric(candidate[column], errors="coerce")
    candidate = candidate.dropna(subset=["Date", "Open", "High", "Low", "Close"]).sort_values("Date")
    if candidate.empty or not np.isfinite(candidate[["Open", "High", "Low", "Close"]].to_numpy()).all():
        return yahoo_frame, yahoo_error
    valid_ohlc = (
        (candidate["High"] >= candidate["Low"])
        & (candidate["High"] >= candidate[["Open", "Close"]].max(axis=1))
        & (candidate["Low"] <= candidate[["Open", "Close"]].min(axis=1))
    )
    if not valid_ohlc.all():
        return yahoo_frame, yahoo_error
    candidate = candidate.drop_duplicates("Date", keep="last").reset_index(drop=True)

    # Require the same latest completed daily session and a close within 0.5% of Yahoo.
    # If Yahoo is unavailable or the feeds disagree, fail closed to the existing route.
    if yahoo_frame.empty or "Close" not in yahoo_frame.columns:
        return yahoo_frame, yahoo_error
    yahoo_check = yahoo_frame.copy()
    yahoo_check["Date"] = pd.to_datetime(yahoo_check["Date"], errors="coerce")
    candidate["Date"] = pd.to_datetime(candidate["Date"], errors="coerce")
    yahoo_check = yahoo_check.dropna(subset=["Date", "Close"]).sort_values("Date")
    candidate = candidate.dropna(subset=["Date", "Close"]).sort_values("Date")
    if yahoo_check.empty or candidate.empty:
        return yahoo_frame, yahoo_error
    yahoo_latest = yahoo_check.iloc[-1]
    fyers_latest = candidate.iloc[-1]
    yahoo_day = pd.Timestamp(yahoo_latest["Date"]).date()
    fyers_day = pd.Timestamp(fyers_latest["Date"]).date()
    yahoo_close = float(yahoo_latest["Close"])
    fyers_close = float(fyers_latest["Close"])
    if yahoo_day != fyers_day or yahoo_close <= 0 or abs(fyers_close / yahoo_close - 1) > 0.005:
        return yahoo_frame, yahoo_error

    candidate["Source"] = "FYERS (validated against Yahoo)"
    return candidate.reset_index(drop=True), None


# Keep the shared short-lived Yahoo history cache available across browser sessions.
# Its existing 120-second TTL bounds data age; the manual Refresh ALL control still clears it.

# Public-data universe used to make stock research less manual. Industry labels are static classifications,
# while prices are fetched live from Yahoo Finance and must be verified against source timestamps.
AUTO_UNIVERSE = {
    "RELIANCE.NS": "Energy", "TCS.NS": "IT", "INFY.NS": "IT", "HCLTECH.NS": "IT",
    "WIPRO.NS": "IT", "TECHM.NS": "IT", "HDFCBANK.NS": "Financials", "ICICIBANK.NS": "Financials",
    "SBIN.NS": "Financials", "KOTAKBANK.NS": "Financials", "AXISBANK.NS": "Financials",
    "BAJFINANCE.NS": "Financials", "BAJAJFINSV.NS": "Financials", "BHARTIARTL.NS": "Telecom",
    "ITC.NS": "FMCG", "HINDUNILVR.NS": "FMCG", "NESTLEIND.NS": "FMCG", "TATAMOTORS.NS": "Auto",
    "M&M.NS": "Auto", "MARUTI.NS": "Auto", "SUNPHARMA.NS": "Pharma", "DRREDDY.NS": "Pharma",
    "CIPLA.NS": "Pharma", "LT.NS": "Industrials", "ULTRACEMCO.NS": "Cement", "TATASTEEL.NS": "Metals",
    "JSWSTEEL.NS": "Metals", "NTPC.NS": "Utilities", "POWERGRID.NS": "Utilities", "ONGC.NS": "Energy",
    "COALINDIA.NS": "Energy", "ASIANPAINT.NS": "Consumer", "TITAN.NS": "Consumer", "ADANIPORTS.NS": "Infrastructure",
    "TRENT.NS": "Retail", "BEL.NS": "Industrials", "INDUSINDBK.NS": "Financials",
}

@st.cache_data(ttl=21600, show_spinner=False)
def get_auto_universe(period: str = "2y") -> pd.DataFrame:
    """Fetch actual daily OHLCV for a fixed large-cap universe; return empty data on source failure."""
    tickers = list(AUTO_UNIVERSE)
    try:
        raw = yf.download(tickers, period=period, interval="1d", auto_adjust=False, group_by="ticker",
                          threads=False, progress=False, actions=False)
        if raw is None or raw.empty:
            return pd.DataFrame()
        rows=[]
        for ticker in tickers:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if ticker not in raw.columns.get_level_values(0):
                        continue
                    part=raw[ticker].copy()
                else:
                    part=raw.copy()
                part=part.reset_index()
                date_col="Date" if "Date" in part.columns else "Datetime"
                if date_col not in part.columns or "Close" not in part.columns:
                    continue
                part=part.rename(columns={date_col:"Date"})
                part["Date"]=pd.to_datetime(part["Date"],errors="coerce")
                part["Symbol"]=ticker.replace(".NS","")
                part["Industry"]=AUTO_UNIVERSE[ticker]
                for c in ["Open","High","Low","Close","Volume"]:
                    if c in part.columns: part[c]=pd.to_numeric(part[c],errors="coerce")
                part=part.dropna(subset=["Date","Close"])
                if not part.empty:
                    rows.append(part[[c for c in ["Date","Symbol","Industry","Open","High","Low","Close","Volume"] if c in part.columns]])
            except Exception:
                continue
        return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
    except Exception:
        return pd.DataFrame()

def get_news_rss(query: str, limit: int = 12) -> tuple[pd.DataFrame, str | None]:
    """Fetch public Google News RSS search results; headlines are attributed and never treated as verified causal explanations."""
    import xml.etree.ElementTree as ET
    from urllib.parse import quote_plus
    try:
        url = "https://news.google.com/rss/search?q=" + quote_plus(query) + "&hl=en-IN&gl=IN&ceid=IN:en"
        response = requests.get(url, headers={"User-Agent":"Mozilla/5.0 MarketIntelligenceTerminal/1.0"}, timeout=12)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        rows = []
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            source = item.find("source")
            publisher = (source.text or "").strip() if source is not None else ""
            published_at = pd.to_datetime(pub, errors="coerce", utc=True)
            if title and link:
                rows.append({"Published (RSS)":pub,"_published_sort":published_at,"Headline":title,"Publisher":publisher,"Source link":link})
        if not rows:
            return pd.DataFrame(), "RSS returned no headline rows."
        frame = pd.DataFrame(rows)
        # RSS relevance feeds can return mixed dates; sort newest first, with unparseable dates last.
        frame = frame.sort_values("_published_sort", ascending=False, na_position="last", kind="stable")
        frame = frame.drop(columns=["_published_sort"])
        return frame.reset_index(drop=True), None
    except Exception as exc:
        return pd.DataFrame(), f"News RSS unavailable: {type(exc).__name__}: {str(exc)[:150]}"


def indicators(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    close = out["Close"]
    for n in [5, 11, 20, 50, 100, 200]:
        out[f"SMA {n}"] = close.rolling(n, min_periods=n).mean()
        out[f"EMA {n}"] = close.ewm(span=n, adjust=False, min_periods=n).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI 14"] = 100 - 100 / (1 + rs)
    out.loc[(loss == 0) & gain.notna(), "RSI 14"] = 100
    if {"High", "Low"}.issubset(out.columns):
        out["Daily Range"] = out["High"] - out["Low"]
        for n in [5, 10, 14, 20]:
            out[f"ADR {n}"] = out["Daily Range"].rolling(n, min_periods=n).mean()
        prev_close = close.shift(1)
        tr = pd.concat([out["High"]-out["Low"], (out["High"]-prev_close).abs(), (out["Low"]-prev_close).abs()], axis=1).max(axis=1)
        out["ATR 14"] = tr.rolling(14, min_periods=14).mean()
    out["Return %"] = close.pct_change() * 100
    return out

def fmt(value, decimals=2):
    try:
        if pd.isna(value): return "—"
        return f"{float(value):,.{decimals}f}"
    except Exception:
        return "—"

def tv_widget(kind: str, config: dict, height: int = 500):
    config_json = json.dumps(config, ensure_ascii=False).replace("</", "<\\/")
    script = f'''<div class="tradingview-widget-container" style="height:{height}px;width:100%"><div class="tradingview-widget-container__widget" style="height:calc(100% - 28px);width:100%"></div><div class="tradingview-widget-copyright"><a href="https://www.tradingview.com/" rel="noopener nofollow" target="_blank"><span>TradingView</span></a></div><script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-{kind}.js" async>{config_json}</script></div>'''
    components.html(script, height=height + 10, scrolling=False)

def advanced_chart(symbol: str, height: int = 720):
    tv_widget("advanced-chart", {"autosize": True, "symbol": symbol, "interval": "D", "timezone": "Asia/Kolkata", "theme": "dark", "style": "1", "locale": "en", "allow_symbol_change": True, "calendar": False, "support_host": "https://www.tradingview.com"}, height)

def quote_snapshot(df: pd.DataFrame):
    if df.empty: return None
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else None
    # Quote APIs can provide a more reliable session change than deriving it from
    # synthetic rows or daily history. Use it whenever both explicit fields exist.
    explicit_change = pd.to_numeric(last.get("DailyChange"), errors="coerce")
    explicit_pct = pd.to_numeric(last.get("DailyChangePct"), errors="coerce")
    if pd.notna(explicit_change) and pd.notna(explicit_pct):
        change, pct = float(explicit_change), float(explicit_pct)
    else:
        last_close = pd.to_numeric(last.get("Close"), errors="coerce")
        prev_close = pd.to_numeric(prev.get("Close"), errors="coerce") if prev is not None else np.nan
        change = float(last_close - prev_close) if pd.notna(last_close) and pd.notna(prev_close) else np.nan
        pct = change / float(prev_close) * 100 if pd.notna(change) and pd.notna(prev_close) and float(prev_close) != 0 else np.nan
    return last, change, pct

if active_page == "Main Dashboard":
    dashboard_section = st.sidebar.radio(
        "Main Dashboard sections",
        [
            "Sector & Microsector Dashboard",
            "HVQ Scanner",
            "1-Hour Strength Screener",
            "Weakness & Breakdown Radar",
            "Fresh Breakdown",
            "Momentum Intelligence",
        ],
        index=0,
        key="canonical_dashboard_section_navigation",
    )
    if dashboard_section == "Sector & Microsector Dashboard":
        # Pull key instruments. The sidebar interval controls intraday bars; daily history is used for indicators.
        market_data: dict[str, pd.DataFrame] = {}
        market_errors: dict[str, str | None] = {}
        with st.spinner("Loading best-effort public market data…"):
            for name, ticker in INDEXES.items():
                # Brent Crude must always come exclusively from OilPrice.com.
                # If OilPrice.com is unavailable or its quote cannot be parsed, show unavailable;
                # do not silently substitute another provider.
                if name == "Brent Crude":
                    hist, err = get_oilprice_brent_quote()
                elif name == "NIFTY 50":
                    hist, err = get_main_index_history(ticker, period, "1d", "NSE:NIFTY50-INDEX")
                elif name == "BANK NIFTY":
                    hist, err = get_main_index_history(ticker, period, "1d", "NSE:NIFTYBANK-INDEX")
                else:
                    hist, err = get_history(ticker, period, "1d")
                market_data[name], market_errors[name] = hist, err
        
        @st.cache_data(ttl=180, show_spinner=False)
        def get_nse_index_archive_latest() -> tuple[pd.DataFrame, str | None]:
            """Fetch several recent official NSE daily archives and select the newest actual trading date."""
            try:
                today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36",
                    "Cache-Control": "no-cache, no-store, max-age=0",
                    "Pragma": "no-cache",
                }
                candidates = []
                errors = []
                # Do not stop at the first valid file: an archive named for today can contain
                # an older session. Compare the actual Index Date inside every recent file.
                for offset in range(0, 8):
                    day = today - pd.Timedelta(days=offset)
                    response = None
                    last_host_error = None
                    # NSE serves the same official archive through two hostnames. Cloud
                    # deployments can be blocked/rate-limited on one hostname while the
                    # alternate archive host remains reachable.
                    for archive_host in ("archives.nseindia.com", "nsearchives.nseindia.com"):
                        url = f"https://{archive_host}/content/indices/ind_close_all_{day:%d%m%Y}.csv"
                        try:
                            candidate_response = requests.get(
                                url, params={"_": int(time.time())}, headers=headers, timeout=12
                            )
                            if candidate_response.status_code == 404:
                                continue
                            candidate_response.raise_for_status()
                            if len(candidate_response.content) < 5000:
                                last_host_error = f"{archive_host}: short archive response"
                                continue
                            response = candidate_response
                            break
                        except Exception as host_exc:
                            last_host_error = f"{archive_host}: {type(host_exc).__name__}"
                    if response is None:
                        if last_host_error:
                            errors.append(f"{day:%d-%b}: {last_host_error}")
                        continue
                    try:
                        frame = pd.read_csv(pd.io.common.BytesIO(response.content))
                        required = {"Index Name", "Index Date", "Open", "High", "Low", "Closing"}
                        if not required.issubset(frame.columns):
                            errors.append(f"{day:%d-%b}: unexpected archive columns")
                            continue
                        frame["Index Date"] = pd.to_datetime(frame["Index Date"], format="%d-%m-%Y", errors="coerce")
                        frame = frame.dropna(subset=["Index Date"])
                        if frame.empty:
                            continue
                        for col in ["Open", "High", "Low", "Closing", "Volume", "Points Change", "Change(%)"]:
                            if col in frame:
                                frame[col] = pd.to_numeric(frame[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
                        candidates.append(frame)
                    except Exception as exc:
                        errors.append(f"{day:%d-%b}: {type(exc).__name__}")
                if not candidates:
                    detail = "; ".join(errors[-3:])
                    return pd.DataFrame(), "No usable recent NSE index archive was returned." + (f" Details: {detail}" if detail else "")
                combined = pd.concat(candidates, ignore_index=True)
                combined = combined.sort_values("Index Date").drop_duplicates(
                    subset=["Index Name", "Index Date"], keep="last"
                )
                latest_date = combined["Index Date"].max()
                latest = combined[combined["Index Date"] == latest_date].copy()
                latest.attrs["archive_latest_date"] = latest_date.strftime("%d %b %Y")
                return latest, None
            except Exception as exc:
                return pd.DataFrame(), f"NSE archive unavailable: {type(exc).__name__}"
        
        def apply_nse_index_archive(market_data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
            """Append newer official NSE EOD bars to Yahoo history for Indian benchmark indices."""
            archive, archive_error = get_nse_index_archive_latest()
            if archive.empty:
                return market_data
            aliases = {
                "NIFTY 50": {"nifty50", "nifty 50"},
                "BANK NIFTY": {"niftybank", "nifty bank", "bank nifty"},
                "India VIX": {"indiavix", "india vix"},
            }
            for dashboard_name, names in aliases.items():
                matches = archive[archive["Index Name"].astype(str).str.strip().str.lower().isin(names)]
                if matches.empty:
                    continue
                source_row = matches.sort_values("Index Date").iloc[-1]
                official_bar = {
                    "Date": source_row["Index Date"].tz_localize("Asia/Kolkata"),
                    "Open": source_row.get("Open", np.nan),
                    "High": source_row.get("High", np.nan),
                    "Low": source_row.get("Low", np.nan),
                    "Close": source_row.get("Closing", np.nan),
                    "Volume": source_row.get("Volume", np.nan),
                    "Source": "NSE India official archive",
                }
                current = market_data.get(dashboard_name, pd.DataFrame()).copy()
                if current.empty:
                    market_data[dashboard_name] = pd.DataFrame([official_bar])
                    continue
                current_dates = pd.to_datetime(current["Date"], errors="coerce")
                if current_dates.dt.tz is None:
                    current_dates = current_dates.dt.tz_localize("Asia/Kolkata")
                else:
                    current_dates = current_dates.dt.tz_convert("Asia/Kolkata")
                latest_current = current_dates.max()
                if pd.isna(latest_current) or official_bar["Date"] > latest_current:
                    market_data[dashboard_name] = pd.concat([current, pd.DataFrame([official_bar])], ignore_index=True).sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
            return market_data
        
        
        market_data = apply_nse_index_archive(market_data)
        
    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    # Hidden refresh/source note retained in code to keep the dashboard focused on key headings and values.

    if active_page == "Main Dashboard" and dashboard_section == "Sector & Microsector Dashboard":
        # Headline metrics from the latest returned historical bar (not described as real-time).
        headline_names = ["NIFTY 50", "BANK NIFTY", "India VIX", "Brent Crude", "USD/INR"]
        # Responsive headline cards: keep full numeric values readable on narrow mobile screens.
        st.markdown("""
        <style>
        [data-testid="stMetricValue"] {
            font-size: clamp(1.05rem, 2.2vw, 1.65rem) !important;
            white-space: normal !important;
            overflow-wrap: anywhere !important;
            line-height: 1.2 !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: clamp(0.72rem, 1.5vw, 0.9rem) !important;
            white-space: normal !important;
        }
        [data-testid="stMetricDelta"] {
            font-size: clamp(0.68rem, 1.35vw, 0.82rem) !important;
            white-space: normal !important;
            overflow-wrap: anywhere !important;
        }
        </style>
        """, unsafe_allow_html=True)
        cols = st.columns(5)
        for col, name in zip(cols, headline_names):
            df = market_data[name]
            snap = quote_snapshot(df)
            if name in FYERS_BENCHMARK_SYMBOLS:
                symbol = FYERS_BENCHMARK_SYMBOLS[name]
                fyers_snapshot = st.session_state.get("fyers_quote_snapshot", {})
                quote = fyers_snapshot.get(symbol)
                if not quote:
                    if not fyers_config:
                        col.metric(name, "Unavailable", "FYERS not configured")
                    elif not st.session_state.get("fyers_access_token"):
                        col.metric(name, "Unavailable", "Connect FYERS")
                    elif not fyers_snapshot:
                        col.metric(name, "Fetch FYERS above", "Waiting for live quote")
                    else:
                        col.metric(name, "Unavailable", "FYERS quote not returned")
                    continue
                live_price = pd.to_numeric(quote.get("Last price"), errors="coerce")
                live_change = pd.to_numeric(quote.get("Change"), errors="coerce")
                live_pct = pd.to_numeric(quote.get("Change %"), errors="coerce")
                if pd.isna(live_price):
                    col.metric(name, "Unavailable", "FYERS price missing")
                    continue
                delta_text = f"{fmt(live_change)} ({fmt(live_pct)}%) · FYERS"
                if name == "India VIX":
                    delta_text += " · volatility easing" if pd.notna(live_change) and live_change < 0 else (" · volatility rising" if pd.notna(live_change) and live_change > 0 else "")
                    col.metric(name, fmt(live_price), delta_text, delta_color="inverse")
                else:
                    col.metric(name, fmt(live_price), delta_text)
                continue
            if snap:
                last, change, pct = snap
                # Brent Crude is sourced exclusively from OilPrice.com; its public quote may be delayed.
                if name == "Brent Crude":
                    brent_date = pd.to_datetime(last["Date"])
                    brent_age_days = (now_ist.date() - brent_date.date()).days
                    brent_source = str(last.get("Source", "EIA")).strip() if "Source" in df.columns else "EIA"
                    is_eia_source = brent_source.upper().startswith("EIA")
                    if is_eia_source and brent_age_days > 3:
                        col.metric(name, fmt(last["Close"]), f"STALE · EIA date {brent_date.strftime('%d %b %Y')}", delta_color="off")
                        continue
                    if pd.isna(pct) and len(df) >= 2:
                        brent_closes = pd.to_numeric(df["Close"], errors="coerce").dropna()
                        if len(brent_closes) >= 2 and float(brent_closes.iloc[-2]) != 0:
                            change = float(brent_closes.iloc[-1] - brent_closes.iloc[-2])
                            pct = float(change / brent_closes.iloc[-2] * 100)
                if name == "USD/INR":
                    delta_text = f"{fmt(change)} ({fmt(pct)}%)"
                    delta_text += " · INR stronger" if change < 0 else (" · INR weaker" if change > 0 else "")
                    col.metric(name, fmt(last["Close"]), delta_text, delta_color="inverse")
                else:
                    col.metric(name, fmt(last["Close"]), f"{fmt(change)} ({fmt(pct)}%)")
            else:
                col.metric(name, "Unavailable")

        # Show the actual source-candle date so a page-refresh timestamp cannot disguise stale prices.
        headline_dates = []
        for _name in headline_names:
            _frame = market_data.get(_name, pd.DataFrame())
            if not _frame.empty and "Date" in _frame.columns:
                _date = pd.to_datetime(_frame["Date"], errors="coerce").dropna()
                if not _date.empty:
                    _source = str(_frame.iloc[-1].get("Source", "Yahoo Finance"))
                    _age = (now_ist.date() - _date.iloc[-1].date()).days
                    _freshness = " · STALE" if _name in ("NIFTY 50", "BANK NIFTY", "India VIX") and _age > 2 else ""
                    headline_dates.append(f"{_name}: {_date.iloc[-1]:%d %b} ({_source}){_freshness}")
            else:
                headline_dates.append(f"{_name}: unavailable")

    if active_page == "Main Dashboard" and dashboard_section == "Sector & Microsector Dashboard":
        # Daily global-cue sentiment panel is intentionally placed immediately above Market Regime.
        st.subheader("Today's Market Direction · Global Sentiment")
        # Hidden sentiment explanation retained here in code; display the main heading and sentiment output.
        sentiment_parts = []
        sentiment_details = []
        sentiment_errors = []
        def _sentiment_change(label, ticker, weight, inverse=False):
            try:
                # Yahoo Finance can leave the London-listed Reliance GDR on the prior session.
                # Use Sharecast's current quote for this instrument and never present a stale Yahoo bar as today's move.
                if ticker == "RIGD.L":
                    rigd_url = "https://www.sharecast.com/equity/Reliance_Industries_Ltd_GDR_144A/charts"
                    rigd_response = requests.get(
                        rigd_url,
                        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"},
                        timeout=12,
                    )
                    rigd_response.raise_for_status()
                    rigd_text = html.unescape(re.sub(r"<[^>]+>", " ", rigd_response.text))
                    rigd_text = re.sub(r"\s+", " ", rigd_text)
                    rigd_pct_match = re.search(r"%\s*Change\s*([+-]?\d+(?:\.\d+)?)\s*%", rigd_text, re.IGNORECASE)
                    rigd_date_match = re.search(r"(\d{1,2}:\d{2})\s+(\d{1,2}/\d{1,2}/\d{2})", rigd_text)
                    if not rigd_pct_match:
                        raise ValueError("Sharecast did not provide a parseable current percentage change")
                    pct = float(rigd_pct_match.group(1))
                    score = 1 if pct > 0 else -1 if pct < 0 else 0
                    sentiment_parts.append((score, weight))
                    sentiment_signal = "Positive" if score > 0 else "Negative" if score < 0 else "Flat"
                    quote_stamp = f"{rigd_date_match.group(2)} {rigd_date_match.group(1)} UK time" if rigd_date_match else "current quote; timestamp unavailable"
                    sentiment_details.append({"Factor": label, "Weight": f"{weight * 100:g}%", "Latest change": f"{pct:+.2f}%", "Signal": sentiment_signal, "Source bar": f"Sharecast · {quote_stamp}"})
                    return
                adr_tickers = {"INFY", "WIT", "HDB", "IBN"}
                if ticker in adr_tickers:
                    # Ignore page-level timestamps: some quote pages advance their header while
                    # retaining prior-session rows. Only accept a dated Yahoo daily bar.
                    frame, err = get_history(ticker, "1mo", "1d")
                    snap = quote_snapshot(frame)
                    if snap:
                        last, change, pct = snap
                        adr_date = pd.to_datetime(last["Date"], errors="coerce")
                        adr_age_days = (now_ist.date() - adr_date.date()).days if pd.notna(adr_date) else 999
                        # A Friday US ADR daily bar is normally three calendar days old on Monday.
                        # Allow the weekend gap while still rejecting genuinely stale quotes.
                        if pd.notna(pct) and 0 <= adr_age_days <= 3:
                            pct = float(pct)
                            score = 1 if pct > 0 else -1 if pct < 0 else 0
                            sentiment_parts.append((score, weight))
                            sentiment_signal = "Positive" if score > 0 else "Negative" if score < 0 else "Flat"
                            sentiment_details.append({"Factor": label, "Weight": f"{weight * 100:g}%", "Latest change": f"{pct:+.2f}%", "Signal": sentiment_signal, "Source bar": f'{adr_date:%d %b %Y} · Yahoo Finance daily bar'})
                            return
                    sentiment_errors.append(f"{label}: excluded because the latest Yahoo ADR daily bar is older than 2 calendar days or unavailable")
                    return
                frame, err = get_history(ticker, "1mo", "1d")
                snap = quote_snapshot(frame)
                if not snap:
                    sentiment_errors.append(f"{label}: unavailable")
                    return
                last, change, pct = snap
                pct = float(pct)
                score = -1 if pct > 0 else 1 if pct < 0 else 0 if inverse else (1 if pct > 0 else -1 if pct < 0 else 0)
                # For crude, rising prices are a headwind for India; for ADRs/GIFT, positive moves are supportive.
                if inverse:
                    score = -1 if pct > 0 else 1 if pct < 0 else 0
                else:
                    score = 1 if pct > 0 else -1 if pct < 0 else 0
                sentiment_parts.append((score, weight))
                # Signal is India-market impact, not simply whether the instrument rose or fell.
                # Rising Brent is negative for India; falling Brent is positive. ADRs follow their price move.
                sentiment_signal = ("Positive" if score > 0 else "Negative" if score < 0 else "Flat")
                sentiment_details.append({"Factor": label, "Weight": f"{weight * 100:g}%", "Latest change": f"{pct:+.2f}%", "Signal": sentiment_signal, "Source bar": last["Date"].strftime("%d %b %Y")})
            except Exception:
                sentiment_errors.append(f"{label}: unavailable")

        # Try multiple public GIFT Nifty quote pages because individual sites may block cloud-hosted requests.
        # These public quotes can be delayed/indicative; never silently substitute a different instrument.
        gift_sources = [
            ("GiftCityNifty.com", "https://giftcitynifty.com/"),
            ("Investing.com GIFT Nifty futures", "https://www.investing.com/indices/gift-nifty-50-c1-futures"),
            ("Moneycontrol indicative quote", "https://www.moneycontrol.com/live-index/gift-nifty"),
        ]
        gift_loaded = False
        gift_failures = []
        for gift_source_name, gift_url in gift_sources:
            try:
                gift_response = requests.get(
                    gift_url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36",
                        "Accept-Language": "en-IN,en;q=0.9",
                    },
                    timeout=10,
                )
                gift_response.raise_for_status()
                gift_html = gift_response.text
                gift_text = html.unescape(re.sub(r"<[^>]+>", " ", gift_html))
                gift_text = re.sub(r"\s+", " ", gift_text)
                # First inspect the browser-rendered page's usual text pattern; also search raw HTML
                # because some site templates keep quote values in embedded JSON/data attributes.
                gift_upper = gift_text.upper()
                gift_anchor = gift_upper.find("GIFT NIFTY NSE IFSC")
                if gift_anchor < 0:
                    gift_anchor = gift_upper.find("GIFT NIFTY")
                gift_search_text = gift_text[gift_anchor:gift_anchor + 8000] if gift_anchor >= 0 else gift_text[:8000]
                # Require an actual traded GIFT Nifty level as well as its move.
                # GiftCityNifty publishes a sentence like: "Gift Nifty is trading at
                # 23,561.50, up 159.00 (+0.68%)". Do not mistake the point change for LTP.
                gift_quote_patterns = [
                    re.compile(
                        r"gift\s*nifty(?:\s+nse\s+ifsc)?\s+is\s+trading\s+at\s+([\d,]+\.\d{1,2})\s*,?\s*(up|down)\s+([\d,]+\.\d{1,2})\s*\(\s*([+-]?\d+\.\d{1,2})\s*%\s*\)",
                        re.IGNORECASE,
                    ),
                    re.compile(
                        r"(?:last\s*price|current\s*price|ltp)\s*[:|]?\s*([\d,]+\.\d{1,2}).{0,180}?(?:change|up|down)\s*[:|]?\s*([+-]?[\d,]+\.\d{1,2}).{0,80}?([+-]?\d+\.\d{1,2})\s*%",
                        re.IGNORECASE,
                    ),
                ]
                gift_quote = None
                for pattern in gift_quote_patterns:
                    gift_quote = pattern.search(gift_text)
                    if gift_quote:
                        break
                if not gift_quote:
                    gift_failures.append(f"{gift_source_name}: dated quote level and change not found")
                    continue
                if gift_quote.lastindex == 4:
                    gift_last_price = float(gift_quote.group(1).replace(",", ""))
                    gift_direction = gift_quote.group(2).lower()
                    gift_change_points = float(gift_quote.group(3).replace(",", ""))
                    gift_change_pct = float(gift_quote.group(4))
                    if gift_direction == "down":
                        gift_change_points = -abs(gift_change_points)
                        gift_change_pct = -abs(gift_change_pct)
                    else:
                        gift_change_points = abs(gift_change_points)
                        gift_change_pct = abs(gift_change_pct)
                else:
                    gift_last_price = float(gift_quote.group(1).replace(",", ""))
                    gift_change_points = float(gift_quote.group(2).replace(",", ""))
                    gift_change_pct = float(gift_quote.group(3))
                if gift_last_price <= 0:
                    gift_failures.append(f"{gift_source_name}: invalid GIFT Nifty level")
                    continue
                gift_score = 1 if gift_change_pct > 0 else -1 if gift_change_pct < 0 else 0

                # Keep the existing 60% GIFT weight when it is positive.
                # When negative, scale its influence by the size of the point drop:
                # 30-59 pts = 10%, 60-89 = 20%, 90-119 = 30%,
                # 120-149 = 50%, and 150+ = 60%. Below 30 negative points = 0%.
                if gift_change_points < 0:
                    gift_drop_points = abs(gift_change_points)
                    if gift_drop_points >= 150:
                        gift_weight = 0.60
                    elif gift_drop_points >= 120:
                        gift_weight = 0.50
                    elif gift_drop_points >= 90:
                        gift_weight = 0.30
                    elif gift_drop_points >= 60:
                        gift_weight = 0.20
                    elif gift_drop_points >= 30:
                        gift_weight = 0.10
                    else:
                        gift_weight = 0.0
                else:
                    gift_weight = 0.60

                sentiment_parts.append((gift_score, gift_weight))
                gift_asof_match = re.search(r"Last updated:\s*([^·]{1,80})", gift_search_text, flags=re.IGNORECASE)
                gift_asof = gift_asof_match.group(1).strip()[:24] if gift_asof_match else "Timestamp unavailable"
                sentiment_details.append({
                    "Factor": f"GIFT Nifty · {gift_source_name}",
                    "Weight": f"{gift_weight * 100:g}%",
                    "Latest change": f"{gift_last_price:,.2f} · {gift_change_pct:+.2f}% ({gift_change_points:+,.2f} pts)",
                    "Signal": "Positive" if gift_score > 0 else "Negative" if gift_score < 0 else "Flat",
                    "Source bar": gift_asof,
                })
                gift_loaded = True
                break
            except Exception as exc:
                gift_failures.append(f"{gift_source_name}: {exc.__class__.__name__}")
        if not gift_loaded:
            # Never display a remembered GIFT Nifty value as if it were current.
            # Missing live data remains unavailable and contributes no sentiment score.
            sentiment_details.append({
                "Factor": "GIFT Nifty · live quote unavailable",
                "Weight": "60% (not scored)",
                "Latest change": "Unavailable",
                "Signal": "Unavailable",
                "Source bar": "No verified current source quote",
            })
            sentiment_errors.append("GIFT Nifty live quote unavailable; excluded from the weighted sentiment score (" + "; ".join(gift_failures) + ")")
        # Use the OilPrice.com Brent quote already loaded for the dashboard.
        try:
            brent_frame = market_data.get("Brent Crude", pd.DataFrame())
            brent_snap = quote_snapshot(brent_frame)
            if brent_snap:
                last, change, pct = brent_snap
                brent_date = pd.to_datetime(last["Date"])
                brent_source = str(last.get("Source", "EIA")).strip() if "Source" in brent_frame.columns else "EIA"
                brent_age_days = (now_ist.date() - brent_date.date()).days
                if brent_source.upper().startswith("EIA") and brent_age_days > 3:
                    sentiment_errors.append(f"Brent crude excluded from sentiment: EIA observation is stale ({brent_date.strftime('%Y-%m-%d')}, {brent_age_days} days old)")
                else:
                    contribution = -float(np.clip(pct, -5, 5)) * 0.10
                    sentiment_parts.append((contribution, 0.10))
                    sentiment_details.append({
                        "Factor": "Brent crude (inverse impact)",
                        "Latest change": f"{fmt(change)} ({fmt(pct)}%)",
                        "Signal": "Positive" if change < 0 else "Negative" if change > 0 else "Neutral",
                        "Source bar": brent_date.strftime("%Y-%m-%d %H:%M IST") + " · " + brent_source,
                    })
            else:
                sentiment_errors.append("Brent crude: OilPrice.com source unavailable")
        except Exception as exc:
            sentiment_errors.append("Brent crude source error: " + type(exc).__name__)
        _sentiment_change("USD/INR (inverse impact)", "INR=X", 0.05, inverse=True)

        # Fetch the latest NSE-published cash-market FII/FPI and DII net flows.
        # Prefer NSE's JSON endpoint; retain HTML-table parsing as a fallback. Never invent values.
        def _nse_fii_dii_latest():
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "en-IN,en;q=0.9",
                "Referer": "https://www.nseindia.com/reports/fii-dii",
                "Connection": "keep-alive",
            }

            def _number(value):
                if value is None:
                    return np.nan
                return pd.to_numeric(str(value).replace(",", "").replace("₹", "").strip(), errors="coerce")

            def _date_text(value):
                parsed = pd.to_datetime(str(value).strip(), errors="coerce", dayfirst=True)
                return parsed.strftime("%d %b %Y") if pd.notna(parsed) else str(value).strip() or "Date unavailable"

            def _normalize_records(records):
                if isinstance(records, dict):
                    records = records.get("data", records.get("dataTable", records.get("rows", [records])))
                if not isinstance(records, list):
                    return {}
                rows = []
                for item in records:
                    if not isinstance(item, dict):
                        continue
                    lowered = {str(k).strip().lower(): v for k, v in item.items()}
                    category = str(lowered.get("category", lowered.get("investorcategory", ""))).upper()
                    if "FII" in category or "FPI" in category:
                        key = "FII/FPI"
                    elif "DII" in category:
                        key = "DII"
                    else:
                        # Some NSE API responses provide the two categories as paired fields.
                        continue
                    net_raw = lowered.get("netvalue", lowered.get("net value", lowered.get("net", None)))
                    if net_raw is None:
                        net_raw = lowered.get("fiinet" if key == "FII/FPI" else "diinet")
                    net_value = _number(net_raw)
                    if pd.isna(net_value):
                        continue
                    date_raw = lowered.get("date", lowered.get("tradedate", ""))
                    parsed_date = pd.to_datetime(str(date_raw), errors="coerce", dayfirst=True)
                    rows.append((key, float(net_value), parsed_date, _date_text(date_raw)))
                if not rows:
                    # Alternate API shape: one record may contain fiinet/diinet and one shared date.
                    for item in records:
                        if not isinstance(item, dict):
                            continue
                        lowered = {str(k).strip().lower(): v for k, v in item.items()}
                        date_raw = lowered.get("date", "")
                        parsed_date = pd.to_datetime(str(date_raw), errors="coerce", dayfirst=True)
                        for key, field in [("FII/FPI", "fiinet"), ("DII", "diinet")]:
                            value = _number(lowered.get(field))
                            if pd.notna(value):
                                rows.append((key, float(value), parsed_date, _date_text(date_raw)))
                result = {}
                for key, net_value, parsed_date, date_label in rows:
                    current = result.get(key)
                    if current is None or (pd.notna(parsed_date) and (pd.isna(current.get("_parsed_date")) or parsed_date > current["_parsed_date"])):
                        result[key] = {"net": net_value, "date": date_label, "_parsed_date": parsed_date}
                # Only publish the pair when both categories have a valid, matching reporting date.
                # This prevents a newer FII value being combined with an older DII value.
                if "FII/FPI" not in result or "DII" not in result:
                    return {}
                fii_date = result["FII/FPI"].get("_parsed_date")
                dii_date = result["DII"].get("_parsed_date")
                # Compare parsed dates when possible. If the source date format cannot be parsed,
                # accept only identical normalized date labels instead of suppressing valid values.
                dates_match = (
                    pd.notna(fii_date) and pd.notna(dii_date)
                    and pd.Timestamp(fii_date).date() == pd.Timestamp(dii_date).date()
                )
                if pd.isna(fii_date) or pd.isna(dii_date):
                    fii_label = re.sub(r"[^a-z0-9]", "", str(result["FII/FPI"].get("date", "")).lower())
                    dii_label = re.sub(r"[^a-z0-9]", "", str(result["DII"].get("date", "")).lower())
                    dates_match = bool(fii_label) and fii_label == dii_label
                if not dates_match:
                    return {}
                for value in result.values():
                    value.pop("_parsed_date", None)
                return result

            session = requests.Session()
            try:
                # Warm the session to obtain the NSE cookies required by its data endpoint.
                session.get("https://www.nseindia.com/", headers=headers, timeout=10)
                api_response = session.get("https://www.nseindia.com/api/fiidiiTradeReact", headers=headers, timeout=15)
                api_response.raise_for_status()
                api_data = api_response.json()
                normalized = _normalize_records(api_data)
                if normalized:
                    return normalized
            except Exception:
                pass

            # Fallback: parse the official NSE report tables if the JSON endpoint is blocked or changes.
            try:
                page_response = session.get("https://www.nseindia.com/reports/fii-dii", headers=headers, timeout=15)
                page_response.raise_for_status()
                for table in pd.read_html(page_response.text):
                    table = table.copy()
                    if isinstance(table.columns, pd.MultiIndex):
                        table.columns = [" ".join(str(part) for part in col if str(part) != "nan").strip() for col in table.columns]
                    cols = {str(col).strip().lower(): col for col in table.columns}
                    category_col = next((col for name, col in cols.items() if "category" in name), None)
                    net_col = next((col for name, col in cols.items() if "net value" in name), None)
                    date_col = next((col for name, col in cols.items() if name == "date" or name.endswith(" date") or "date" in name), None)
                    if category_col is None or net_col is None:
                        continue
                    records = []
                    for _, row in table.iterrows():
                        category = str(row.get(category_col, "")).strip().upper()
                        if "FII" not in category and "FPI" not in category and "DII" not in category:
                            continue
                        records.append({
                            "category": category,
                            "date": row.get(date_col, "") if date_col is not None else "",
                            "netValue": row.get(net_col),
                        })
                    normalized = _normalize_records(records)
                    if normalized:
                        return normalized
            except Exception:
                pass

            # Last-resort fallback: independent public collector that publishes NSE-sourced
            # daily cash-market flows as JSON. Reject placeholders, stale dates, and mismatched values.
            try:
                fallback_url = "https://chirag127.github.io/fii-dii-activity-api/data/latest.json"
                fallback_response = requests.get(
                    fallback_url,
                    headers={"User-Agent": headers["User-Agent"], "Accept": "application/json"},
                    timeout=10,
                )
                fallback_response.raise_for_status()
                payload = fallback_response.json()
                source_name = str(payload.get("source", "")).strip().lower()
                date_raw = payload.get("date", "")
                parsed_date = pd.to_datetime(str(date_raw), errors="coerce", dayfirst=True)
                today = pd.Timestamp.now(tz="Asia/Kolkata").date()
                if source_name not in {"", "placeholder"} and pd.notna(parsed_date) and 0 <= (today - parsed_date.date()).days <= 5:
                    equity = payload.get("equity", {})
                    fii_net = _number(equity.get("fii_net"))
                    dii_net = _number(equity.get("dii_net"))
                    if pd.notna(fii_net) and pd.notna(dii_net):
                        date_label = _date_text(date_raw)
                        label = f"Public FII/DII fallback ({source_name})"
                        return {
                            "FII/FPI": {"net": float(fii_net), "date": date_label, "source": label},
                            "DII": {"net": float(dii_net), "date": date_label, "source": label},
                        }
            except Exception:
                pass

            # Secondary public-source fallback: Groww publishes the same daily cash-market flow
            # figures in a structured HTML table when NSE endpoints are blocked for cloud hosts.
            try:
                groww_response = requests.get(
                    "https://groww.in/fii-dii-data",
                    headers={
                        "User-Agent": headers["User-Agent"],
                        "Accept-Language": "en-IN,en;q=0.9",
                    },
                    timeout=12,
                )
                groww_response.raise_for_status()
                for table in pd.read_html(groww_response.text):
                    table = table.copy()
                    if isinstance(table.columns, pd.MultiIndex):
                        table.columns = [" ".join(str(part) for part in col if str(part) != "nan").strip() for col in table.columns]
                    column_names = {str(col).strip().lower(): col for col in table.columns}
                    date_col = next((col for name, col in column_names.items() if name == "date" or "date" in name), None)
                    fii_col = next((col for name, col in column_names.items() if "fii" in name and ("net" in name or "buy/sell" in name)), None)
                    dii_col = next((col for name, col in column_names.items() if "dii" in name and ("net" in name or "buy/sell" in name)), None)
                    if fii_col is None or dii_col is None:
                        # Groww's daily table may use grouped headers; inspect flattened labels.
                        continue
                    for _, row in table.iterrows():
                        date_raw = row.get(date_col, "") if date_col is not None else ""
                        parsed_date = pd.to_datetime(str(date_raw), errors="coerce", dayfirst=True)
                        today = pd.Timestamp.now(tz="Asia/Kolkata").date()
                        if pd.isna(parsed_date) or not 0 <= (today - parsed_date.date()).days <= 5:
                            continue
                        fii_net = _number(row.get(fii_col))
                        dii_net = _number(row.get(dii_col))
                        if pd.notna(fii_net) and pd.notna(dii_net):
                            date_label = _date_text(date_raw)
                            label = "Groww (NSE cash-market data)"
                            return {
                                "FII/FPI": {"net": float(fii_net), "date": date_label, "source": label},
                                "DII": {"net": float(dii_net), "date": date_label, "source": label},
                            }
            except Exception:
                pass
            return {}

        fii_dii_flows = _nse_fii_dii_latest()
        for flow_name, flow_weight in [("FII/FPI", 0.025), ("DII", 0.0)]:
            flow = fii_dii_flows.get(flow_name)
            if flow is None:
                sentiment_errors.append(f"{flow_name} cash-market flow: unavailable from configured sources")
                sentiment_details.append({"Factor": f"{flow_name} net flow (cash market)", "Weight": f"{flow_weight * 100:g}%", "Latest change": "Unavailable", "Signal": "Unavailable", "Source bar": "No verified data retrieved"})
                continue
            net_flow = flow["net"]
            flow_score = 1 if net_flow > 0 else -1 if net_flow < 0 else 0
            sentiment_parts.append((flow_score, flow_weight))
            sentiment_details.append({
                "Factor": f"{flow_name} net flow (cash market)",
                "Weight": f"{flow_weight * 100:g}%",
                "Latest change": f"₹{net_flow:+,.2f} crore",
                "Signal": "Positive" if flow_score > 0 else "Negative" if flow_score < 0 else "Flat",
                "Source bar": f'{flow["date"]} · {flow.get("source", "NSE")}',
            })
        _sentiment_change("Infosys ADR", "INFY", 0.10, inverse=False)
        _sentiment_change("Wipro ADR", "WIT", 0.00, inverse=False)
        _sentiment_change("HDFC Bank ADR", "HDB", 0.10, inverse=False)
        _sentiment_change("ICICI Bank ADR", "IBN", 0.00, inverse=False)
        _sentiment_change("Reliance Industries GDR", "RIGD.L", 0.025, inverse=False)
        # Do not publish a confident full-market direction when the highest-weight GIFT Nifty cue is missing.
        # Partial score remains visible for transparency, but the headline is explicitly marked incomplete.
        # Only a quote successfully parsed during this run counts as live/usable GIFT Nifty.
        # The stale reference row is displayed for context but must never satisfy this check.
        gift_available = bool(gift_loaded)
        sentiment_weight = sum(weight for _, weight in sentiment_parts)
        sentiment_score = sum(score * weight for score, weight in sentiment_parts) / sentiment_weight if sentiment_weight else np.nan
        if not gift_available:
            sentiment_color, sentiment_label = "#f59e0b", "INCOMPLETE · GIFT Nifty unavailable"
        elif pd.notna(sentiment_score) and sentiment_score >= 0.25:
            sentiment_color, sentiment_label = "#22c55e", "POSITIVE · Bullish bias"
        elif pd.notna(sentiment_score) and sentiment_score <= -0.25:
            sentiment_color, sentiment_label = "#ef4444", "NEGATIVE · Bearish bias"
        elif pd.notna(sentiment_score):
            sentiment_color, sentiment_label = "#f59e0b", "MIXED · Wait for confirmation"
        else:
            sentiment_color, sentiment_label = "#94a3b8", "UNAVAILABLE · Insufficient market cues"
        # Compact layout: keep the existing font sizes, put the summary in a single horizontal strip,
        # then give the complete factor table the full available width.
        st.markdown(
            f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px 22px;'
            f'border:1px solid #343a46;border-left:5px solid {sentiment_color};border-radius:12px;'
            f'padding:10px 14px;margin-bottom:10px;">'
            f'<div style="font-size:13px;color:#aeb6c2;">PREDICTED NIFTY DIRECTION</div>'
            f'<div style="font-size:clamp(19px,2.8vw,27px);font-weight:750;color:{sentiment_color};">{sentiment_label}</div>'
            f'<div style="font-size:12px;color:#aeb6c2;">Weighted cue score: {f"{sentiment_score:+.2f}" if pd.notna(sentiment_score) else "—"}</div>'
            f'<div style="font-size:12px;color:#aeb6c2;">Updated {now_ist:%d %b %Y %H:%M IST}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if sentiment_details:
            # Keep factor weights in the scoring logic, but hide the Weight column from the dashboard table.
            sentiment_df = pd.DataFrame(sentiment_details).drop(columns=["Weight"], errors="ignore")

            def _sentiment_cell_style(value):
                text_value = str(value).strip().lower()
                if text_value == "positive":
                    return "color: #22c55e; font-weight: 700; background-color: rgba(34,197,94,0.10)"
                if text_value == "negative":
                    return "color: #ef4444; font-weight: 700; background-color: rgba(239,68,68,0.10)"
                if text_value == "flat":
                    return "color: #f59e0b; font-weight: 700; background-color: rgba(245,158,11,0.10)"
                return ""

            def _sentiment_change_style(row):
                signal = str(row.get("Signal", "")).lower()
                if signal == "positive":
                    color = "#22c55e"
                elif signal == "negative":
                    color = "#ef4444"
                else:
                    color = "#f59e0b"
                return [f"color: {color}; font-weight: 600" if col == "Latest change" else "" for col in row.index]

            styled_sentiment = sentiment_df.style.applymap(_sentiment_cell_style, subset=["Signal"]).apply(_sentiment_change_style, axis=1)
            # Split the 10 factors into two compact tables to reduce vertical scrolling.
            sentiment_left, sentiment_right = st.columns(2, gap="small")
            with sentiment_left:
                st.dataframe(styled_sentiment.data.iloc[:5].style.applymap(_sentiment_cell_style, subset=["Signal"]).apply(_sentiment_change_style, axis=1), use_container_width=True, hide_index=True)
            with sentiment_right:
                st.dataframe(styled_sentiment.data.iloc[5:].style.applymap(_sentiment_cell_style, subset=["Signal"]).apply(_sentiment_change_style, axis=1), use_container_width=True, hide_index=True)
        else:
            st.warning("No usable global cue data returned. No direction is guessed.")
        # Unavailable-factor details are retained in sentiment_errors but not displayed.
        # Hidden sentiment methodology note retained in code; keep the panel visually concise.

        # At-a-glance regime panel is intentionally placed above the navigation tabs.
        st.subheader("Market regime & trend strength")
        @st.cache_data(ttl=86400, show_spinner=False)
        def get_nifty500_symbols() -> tuple[list[str], str | None]:
            """Return only the canonical F&O master tickers for the regime selector."""
            try:
                _, _, _fno_master = load_canonical_microsectors()
                return sorted(_fno_master["Yahoo_Symbol"].astype(str).unique().tolist()), None
            except Exception as exc:
                return [], f"Canonical F&O master unavailable ({exc.__class__.__name__})."

        nifty500_symbols, nifty500_symbols_error = get_nifty500_symbols()
        regime_options = list(INDEXES.keys())
        if nifty500_symbols:
            regime_options += [ticker.removesuffix(".NS") for ticker in nifty500_symbols]
        overview_regime_name = st.selectbox(
            "Regime instrument",
            regime_options,
            index=0,
            key="overview_regime_symbol",
            help="Includes the standard indices and the 221 stocks in the canonical F&O master."
        )
        if overview_regime_name in market_data:
            overview_regime_df = market_data[overview_regime_name]
        else:
            overview_regime_df, overview_regime_error = get_history(overview_regime_name + ".NS", period, "1d")
            if overview_regime_df.empty:
                st.warning(f"History unavailable for {overview_regime_name}: {overview_regime_error or nifty500_symbols_error or 'No source data returned.'}")
        if overview_regime_df.empty or len(overview_regime_df) < 30:
            # Keep the Main Dashboard's trend chart, Fear & Greed proxy, and rotation
            # sections available when a selected regime instrument has insufficient history.
            # Fall back to NIFTY 50 only when it has enough returned OHLC rows.
            nifty_fallback_df = market_data.get("NIFTY 50", pd.DataFrame())
            if not nifty_fallback_df.empty and len(nifty_fallback_df) >= 30:
                st.warning(
                    f"Insufficient history for {overview_regime_name}; using NIFTY 50 data "
                    "for the regime and trend display. Sector rotation remains available."
                )
                overview_regime_df = nifty_fallback_df
            else:
                st.warning("Insufficient returned OHLC history to assess regime. No regime label generated.")
        if overview_regime_df.empty or len(overview_regime_df) < 30:
            pass
        else:
            overview_rc = indicators(overview_regime_df).copy()
            if {"High", "Low", "Close"}.issubset(overview_rc.columns):
                overview_prevc = overview_rc["Close"].shift(1)
                overview_tr = pd.concat([(overview_rc["High"]-overview_rc["Low"]), (overview_rc["High"]-overview_prevc).abs(), (overview_rc["Low"]-overview_prevc).abs()], axis=1).max(axis=1)
                overview_up = overview_rc["High"].diff()
                overview_down = -overview_rc["Low"].diff()
                overview_plus_dm = overview_up.where((overview_up > overview_down) & (overview_up > 0), 0.0)
                overview_minus_dm = overview_down.where((overview_down > overview_up) & (overview_down > 0), 0.0)
                overview_atr14 = overview_tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
                overview_pdi = 100 * overview_plus_dm.ewm(alpha=1/14, min_periods=14, adjust=False).mean() / overview_atr14.replace(0, np.nan)
                overview_mdi = 100 * overview_minus_dm.ewm(alpha=1/14, min_periods=14, adjust=False).mean() / overview_atr14.replace(0, np.nan)
                overview_dx = 100 * (overview_pdi-overview_mdi).abs() / (overview_pdi+overview_mdi).replace(0, np.nan)
                overview_adx = overview_dx.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
                overview_last = overview_rc.iloc[-1]
                overview_adx_value = overview_adx.iloc[-1]
                overview_rsi_value = overview_last.get("RSI 14", np.nan)
                overview_prev_rsi = overview_rc["RSI 14"].iloc[-2] if "RSI 14" in overview_rc.columns and len(overview_rc) >= 2 else np.nan
                overview_rsi_delta = overview_rsi_value - overview_prev_rsi if pd.notna(overview_rsi_value) and pd.notna(overview_prev_rsi) else np.nan
                if pd.isna(overview_rsi_value):
                    overview_rsi_zone = "Insufficient RSI data"
                    overview_rsi_color = "#94a3b8"
                elif overview_rsi_value < 40:
                    overview_rsi_zone = "Bearish zone"
                    overview_rsi_color = "#ef4444"
                elif overview_rsi_value > 60:
                    overview_rsi_zone = "Bullish zone"
                    overview_rsi_color = "#22c55e"
                elif pd.isna(overview_rsi_delta) or abs(overview_rsi_delta) < 0.05:
                    overview_rsi_zone = "Neutral · little change"
                    overview_rsi_color = "#94a3b8"
                elif overview_rsi_delta > 0:
                    overview_rsi_zone = "Neutral → Positive"
                    overview_rsi_color = "#22c55e"
                else:
                    overview_rsi_zone = "Neutral → Negative"
                    overview_rsi_color = "#ef4444"
                overview_close = overview_last["Close"]
                overview_ema20 = overview_last.get("EMA 20", np.nan)
                overview_ema50 = overview_last.get("EMA 50", np.nan)
                overview_regime = "Insufficient indicator history"
                if pd.notna(overview_adx_value) and pd.notna(overview_ema20) and pd.notna(overview_ema50):
                    if overview_adx_value >= 25 and overview_close > overview_ema20 > overview_ema50:
                        overview_regime = "Trending bullish"
                    elif overview_adx_value >= 25 and overview_close < overview_ema20 < overview_ema50:
                        overview_regime = "Trending bearish"
                    elif overview_adx_value < 20:
                        overview_regime = "Range / weak trend"
                    else:
                        overview_regime = "Transition / mixed"
                # Return % is in percentage points; convert to decimal before annualizing.
                overview_vol = overview_rc["Return %"].rolling(20).std().iloc[-1] / 100 * np.sqrt(252)
                # Weekly EMA 200 distance is always measured for NIFTY 50, regardless of the selected regime instrument.
                weekly_ema200 = np.nan
                weekly_nifty_close = np.nan
                weekly_nifty_timestamp = "Unavailable"
                weekly_ema_error = None
                try:
                    weekly_nifty = yf.download("^NSEI", period="10y", interval="1wk", auto_adjust=False, progress=False, threads=False)
                    if not weekly_nifty.empty:
                        if isinstance(weekly_nifty.columns, pd.MultiIndex):
                            weekly_nifty.columns = weekly_nifty.columns.get_level_values(0)
                        weekly_nifty = weekly_nifty.rename_axis("Date").reset_index()
                        weekly_nifty.columns = [str(c).strip().title() for c in weekly_nifty.columns]
                        if "Close" in weekly_nifty.columns:
                            weekly_nifty["Close"] = pd.to_numeric(weekly_nifty["Close"], errors="coerce")
                            weekly_nifty = weekly_nifty.dropna(subset=["Close"]).sort_values("Date")
                            if len(weekly_nifty) >= 200:
                                weekly_nifty_close = float(weekly_nifty["Close"].iloc[-1])
                                weekly_ema200 = float(weekly_nifty["Close"].ewm(span=200, adjust=False, min_periods=200).mean().iloc[-1])
                                weekly_nifty_timestamp = pd.to_datetime(weekly_nifty["Date"].iloc[-1]).strftime("%d %b %Y")
                            else:
                                weekly_ema_error = "Fewer than 200 weekly closes returned"
                        else:
                            weekly_ema_error = "Weekly Close column unavailable"
                    else:
                        weekly_ema_error = "Yahoo Finance returned no weekly NIFTY data"
                except Exception as exc:
                    weekly_ema_error = f"Weekly data unavailable ({exc.__class__.__name__})"
                weekly_ema_gap_pct = ((weekly_nifty_close / weekly_ema200) - 1) * 100 if pd.notna(weekly_nifty_close) and pd.notna(weekly_ema200) and weekly_ema200 != 0 else np.nan

                # NIFTY 50 PCR uses actual aggregate put/call open interest from FYERS; no guessed fallback.
                nifty_pcr = np.nan
                nifty_pcr_status = "Connect FYERS for live option-chain PCR"
                nifty_pcr_source_time = "Unavailable"
                if st.session_state.get("fyers_access_token") and fyers_credentials():
                    try:
                        pcr_app_id = fyers_credentials()[0]
                        pcr_token = st.session_state["fyers_access_token"]
                        pcr_chain, pcr_error = fyers_option_chain(pcr_app_id, pcr_token, "NSE:NIFTY50-INDEX", strikecount=10)
                        if not pcr_error:
                            pcr_rows = pcr_chain.get("optionsChain") or pcr_chain.get("options_chain") or []
                            pcr_calls = [row for row in pcr_rows if str(row.get("option_type", "")).upper() == "CE"]
                            pcr_puts = [row for row in pcr_rows if str(row.get("option_type", "")).upper() == "PE"]
                            pcr_call_oi = pcr_chain.get("callOi")
                            pcr_put_oi = pcr_chain.get("putOi")
                            if pcr_call_oi is None:
                                pcr_call_oi = sum(float(row.get("oi") or 0) for row in pcr_calls)
                            if pcr_put_oi is None:
                                pcr_put_oi = sum(float(row.get("oi") or 0) for row in pcr_puts)
                            if float(pcr_call_oi or 0) > 0:
                                nifty_pcr = float(pcr_put_oi or 0) / float(pcr_call_oi)
                                nifty_pcr_status = "Bounce-back chances are high" if nifty_pcr < 0.6 else "Coming-down chances are high" if nifty_pcr > 1.4 else "Neutral PCR range"
                                nifty_pcr_source_time = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y %H:%M IST")
                            else:
                                nifty_pcr_status = "PCR unavailable: call OI is zero or missing"
                        else:
                            nifty_pcr_status = "FYERS option-chain unavailable"
                    except Exception:
                        nifty_pcr_status = "FYERS option-chain unavailable"
                if pd.notna(nifty_pcr) and nifty_pcr < 0.6:
                    nifty_pcr_color = "#22c55e"
                elif pd.notna(nifty_pcr) and nifty_pcr > 1.4:
                    nifty_pcr_color = "#ef4444"
                elif pd.notna(nifty_pcr):
                    nifty_pcr_color = "#f59e0b"
                else:
                    nifty_pcr_color = "#94a3b8"

                if pd.notna(weekly_ema_gap_pct) and weekly_ema_gap_pct >= 13:
                    weekly_ema_color = "#ef4444"
                    weekly_ema_status = "Extended · elevated pullback risk"
                elif pd.notna(weekly_ema_gap_pct) and weekly_ema_gap_pct <= 3:
                    weekly_ema_color = "#22c55e"
                    weekly_ema_status = "Near weekly EMA 200"
                elif pd.notna(weekly_ema_gap_pct) and weekly_ema_gap_pct < 0:
                    weekly_ema_color = "#22c55e"
                    weekly_ema_status = "Below weekly EMA 200"
                elif pd.notna(weekly_ema_gap_pct):
                    weekly_ema_color = "#f59e0b"
                    weekly_ema_status = "Moderately above weekly EMA 200"
                else:
                    weekly_ema_color = "#94a3b8"
                    weekly_ema_status = "Insufficient weekly history"
                regime_cols = st.columns([1.1, 0.8, 0.8, 1.15, 1.15])
                regime_color = "#22c55e" if overview_regime == "Trending bullish" else "#ef4444" if overview_regime == "Trending bearish" else "#f59e0b"
                regime_cols[0].markdown(
                    f'<div style="border:1px solid #343a46;border-radius:12px;padding:12px 14px;min-height:92px;">'
                    f'<div style="font-size:13px;color:#aeb6c2;margin-bottom:8px;">Market regime</div>'
                    f'<div style="font-size:clamp(16px,2.8vw,25px);line-height:1.25;font-weight:650;color:{regime_color};overflow-wrap:anywhere;">{overview_regime}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                adx_color = "#22c55e" if pd.notna(overview_adx_value) and overview_adx_value >= 25 else "#f59e0b" if pd.notna(overview_adx_value) and overview_adx_value >= 20 else "#94a3b8"
                rsi_color = overview_rsi_color
                regime_cols[1].markdown(f'<div style="border:1px solid #343a46;border-left:4px solid {adx_color};border-radius:12px;padding:12px 14px;min-height:92px;"><div style="font-size:13px;color:#aeb6c2;margin-bottom:8px;">ADX 14 · trend strength</div><div style="font-size:clamp(20px,2.8vw,27px);font-weight:700;color:{adx_color};">{fmt(overview_adx_value)}</div><div style="font-size:12px;color:#aeb6c2;">{ "Strong trend" if pd.notna(overview_adx_value) and overview_adx_value >= 25 else "Trend building" if pd.notna(overview_adx_value) and overview_adx_value >= 20 else "Weak trend" }</div></div>', unsafe_allow_html=True)
                regime_cols[2].markdown(f'<div style="border:1px solid #343a46;border-left:4px solid {rsi_color};border-radius:12px;padding:12px 14px;min-height:92px;"><div style="font-size:13px;color:#aeb6c2;margin-bottom:8px;">RSI 14 · momentum</div><div style="font-size:clamp(20px,2.8vw,27px);font-weight:700;color:{rsi_color};">{fmt(overview_rsi_value)}</div><div style="font-size:12px;color:{rsi_color};margin-top:3px;">{overview_rsi_zone}</div></div>', unsafe_allow_html=True)
                weekly_close_text = f"{weekly_nifty_close:,.2f}" if pd.notna(weekly_nifty_close) else "—"
                weekly_ema_text = f"{weekly_ema200:,.2f}" if pd.notna(weekly_ema200) else "—"
                weekly_gap_text = f"{weekly_ema_gap_pct:+.2f}%" if pd.notna(weekly_ema_gap_pct) else "—"
                weekly_subtext = weekly_ema_status if pd.notna(weekly_ema_gap_pct) else weekly_ema_error or weekly_ema_status
                regime_cols[3].markdown(f'<div style="border:1px solid #343a46;border-left:4px solid {weekly_ema_color};border-radius:12px;padding:12px 14px;min-height:92px;"><div style="font-size:13px;color:#aeb6c2;margin-bottom:8px;">NIFTY · Weekly EMA 200 gap</div><div style="font-size:clamp(20px,2.8vw,27px);font-weight:700;color:{weekly_ema_color};">{weekly_gap_text}</div><div style="font-size:12px;color:#aeb6c2;">Close {weekly_close_text} · EMA {weekly_ema_text}</div><div style="font-size:12px;color:{weekly_ema_color};margin-top:4px;">{weekly_subtext}</div></div>', unsafe_allow_html=True)
                nifty_pcr_text = f"{nifty_pcr:.2f}" if pd.notna(nifty_pcr) else "—"
                regime_cols[4].markdown(f'<div style="border:1px solid #343a46;border-left:4px solid {nifty_pcr_color};border-radius:12px;padding:12px 14px;min-height:92px;"><div style="font-size:13px;color:#aeb6c2;margin-bottom:8px;">NIFTY 50 · PCR (OI)</div><div style="font-size:clamp(20px,2.8vw,27px);font-weight:700;color:{nifty_pcr_color};">{nifty_pcr_text}</div><div style="font-size:12px;color:{nifty_pcr_color};margin-top:4px;">{nifty_pcr_status}</div><div style="font-size:11px;color:#aeb6c2;margin-top:4px;">Source: FYERS · {nifty_pcr_source_time}</div></div>', unsafe_allow_html=True)
                # NIFTY 50 support and resistance levels above the Price Trend chart.
                nifty_levels_df = market_data.get("NIFTY 50", pd.DataFrame()).copy()
                if not nifty_levels_df.empty and {"Date", "High", "Low", "Close"}.issubset(nifty_levels_df.columns):
                    # Normalize source timestamps to IST and use the latest completed session
                    # strictly before today. Never use a partial current-day candle.
                    nifty_levels_df["_pivot_date_ist"] = (
                        pd.to_datetime(nifty_levels_df["Date"], errors="coerce", utc=True)
                        .dt.tz_convert("Asia/Kolkata")
                    )
                    for _col in ["High", "Low", "Close"]:
                        nifty_levels_df[_col] = pd.to_numeric(nifty_levels_df[_col], errors="coerce")
                    nifty_levels_df = nifty_levels_df.dropna(subset=["_pivot_date_ist", "High", "Low", "Close"])
                    nifty_today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
                    nifty_levels_df["_pivot_session"] = nifty_levels_df["_pivot_date_ist"].dt.date
                    completed_sessions = nifty_levels_df[nifty_levels_df["_pivot_session"] < nifty_today]
                    if not completed_sessions.empty:
                        nifty_pivot_row = completed_sessions.sort_values("_pivot_date_ist").iloc[-1]
                        nifty_pivot_date = nifty_pivot_row["_pivot_session"]
                        nifty_pivot_age = (nifty_today - nifty_pivot_date).days
                        if nifty_pivot_age <= 7:
                            nifty_ph = float(nifty_pivot_row["High"])
                            nifty_pl = float(nifty_pivot_row["Low"])
                            nifty_pc = float(nifty_pivot_row["Close"])
                            nifty_p = (nifty_ph + nifty_pl + nifty_pc) / 3
                            nifty_s1, nifty_r1 = 2 * nifty_p - nifty_ph, 2 * nifty_p - nifty_pl
                            nifty_s2, nifty_r2 = nifty_p - (nifty_ph - nifty_pl), nifty_p + (nifty_ph - nifty_pl)
                            st.markdown(
                                f'<div style="font-size:12px;font-weight:700;color:#cbd5e1;margin:5px 0 6px;">NIFTY 50 · QUICK SUPPORT / RESISTANCE '
                                f'<span style="font-size:10px;font-weight:400;color:#94a3b8;">Pivot estimates · ref. {nifty_pivot_date:%d %b %Y} · previous completed session</span></div>',
                                unsafe_allow_html=True,
                            )
                            nifty_level_cols = st.columns(5, gap="small")
                            for level_col, level_name, level_value, level_color in zip(
                                nifty_level_cols,
                                ["S2", "S1", "Pivot", "R1", "R2"],
                                [nifty_s2, nifty_s1, nifty_p, nifty_r1, nifty_r2],
                                ["#4ade80", "#22c55e", "#f59e0b", "#fb7185", "#ef4444"],
                            ):
                                level_col.markdown(
                                    f'<div style="border:1px solid #343a46;border-top:2px solid {level_color};border-radius:7px;'
                                    f'padding:9px 4px;text-align:center;background:rgba(15,23,42,.42);min-height:62px;">'
                                    f'<div style="font-size:clamp(11px,1.2vw,13px);font-weight:650;color:#aeb6c2;margin-bottom:5px;">{level_name}</div>'
                                    f'<div style="font-size:clamp(15px,2vw,19px);font-weight:800;line-height:1.2;color:{level_color};white-space:nowrap;">{level_value:,.2f}</div></div>',
                                    unsafe_allow_html=True,
                                )
                            st.caption("Classic pivot estimates for information only; not guaranteed price levels.")
                        else:
                            st.caption(f"NIFTY 50 pivot levels hidden: latest completed-session data is stale ({nifty_pivot_date:%d %b %Y}).")



                # Compact Fear & Greed proxy below Price Trend and above the rotation sections.
                # EMA warm-up uses up to five years of daily history; the visible range
                # still follows the user's Historical lookback selection.
                st.markdown("#### Price trend")
                trend_col = st.container()
                with trend_col:
                    trend_timeframe = st.radio(
                        "Chart timeframe",
                        ["Daily", "Weekly"],
                        horizontal=True,
                        key="overview_regime_trend_timeframe",
                        label_visibility="collapsed",
                    )

                trend_ticker = INDEXES.get(overview_regime_name, overview_regime_name + ".NS")
                trend_history, trend_history_error = get_history(trend_ticker, "5y", "1d")
                if trend_history.empty or not {"Date", "Open", "High", "Low", "Close"}.issubset(trend_history.columns):
                    trend_history = overview_regime_df.copy()
                    trend_history_error = trend_history_error or "Extended history unavailable; using the selected regime history."

                trend_base = trend_history.copy()
                trend_base["Date"] = pd.to_datetime(trend_base["Date"], errors="coerce")
                for _ema_col in ["Open", "High", "Low", "Close", "Volume"]:
                    if _ema_col in trend_base.columns:
                        trend_base[_ema_col] = pd.to_numeric(trend_base[_ema_col], errors="coerce")
                trend_base = trend_base.dropna(subset=["Date", "Close"]).sort_values("Date")
                trend_base = trend_base.drop_duplicates("Date", keep="last").set_index("Date")

                if trend_timeframe == "Weekly":
                    # Build true weekly OHLC candles from daily sessions (week ending Friday).
                    trend_frame = trend_base.resample("W-FRI").agg({
                        "Open": "first",
                        "High": "max",
                        "Low": "min",
                        "Close": "last",
                        **({"Volume": "sum"} if "Volume" in trend_base.columns else {}),
                    }).dropna(subset=["Close"]).reset_index()
                    trend_x_title = "Week ending"
                else:
                    trend_frame = trend_base.reset_index()
                    trend_x_title = "Source candle date"

                for _ema_period in [10, 20, 33, 50, 100, 200]:
                    trend_frame[f"EMA {_ema_period}"] = trend_frame["Close"].ewm(
                        span=_ema_period, adjust=False, min_periods=_ema_period
                    ).mean()

                # Keep the chart window consistent with the sidebar lookback, while
                # retaining the longer pre-window history for correct EMA warm-up.
                trend_days = {"1mo": 31, "3mo": 93, "6mo": 186, "1y": 366, "2y": 732, "5y": 1830}.get(period, 186)
                trend_cutoff = pd.Timestamp.now(tz="Asia/Kolkata") - pd.Timedelta(days=trend_days)
                trend_dates = pd.to_datetime(trend_frame["Date"], errors="coerce")
                if getattr(trend_dates.dt, "tz", None) is not None:
                    trend_dates = trend_dates.dt.tz_convert("Asia/Kolkata")
                trend_visible = trend_frame.loc[trend_dates >= trend_cutoff.tz_localize(None) if getattr(trend_dates.dt, "tz", None) is None else trend_dates >= trend_cutoff].copy()
                # EMA 10 and EMA 33 are permanent overlays. Only the other
                # four EMA periods remain user-selectable.
                ema_options = ["EMA 20", "EMA 50", "EMA 100", "EMA 200"]
                with trend_col:
                    selected_emas = st.segmented_control(
                        "Additional EMA overlays",
                        options=ema_options,
                        selection_mode="multi",
                        default=[],
                        key=f"overview_regime_trend_emas_v3_{trend_timeframe.lower()}",
                        label_visibility="collapsed",
                    ) or []
                selected_emas = ["EMA 10", "EMA 33", *selected_emas]
                trend_fig = go.Figure()
                # EMA 10 and EMA 33 always remain visible; optional overlays add context.
                trend_fig.add_trace(go.Scatter(
                    x=trend_visible["Date"], y=trend_visible["Close"],
                    name="Close", mode="lines",
                    line=dict(color="#60a5fa", width=2.7),
                    hovertemplate="%{x|%d %b %Y}<br>Close: %{y:,.2f}<extra></extra>",
                ))
                trend_colors = {"EMA 10": "#22c55e", "EMA 20": "#f59e0b", "EMA 33": "#fb923c", "EMA 50": "#a78bfa", "EMA 100": "#c084fc", "EMA 200": "#f87171"}
                for _ema_name in ["EMA 10", "EMA 33", *ema_options]:
                    if _ema_name not in selected_emas:
                        continue
                    _ema_period = int(_ema_name.split()[-1])
                    _ema_values = pd.to_numeric(trend_visible[_ema_name], errors="coerce").dropna()
                    _ema_latest = f"{_ema_values.iloc[-1]:,.2f}" if not _ema_values.empty else "N/A"
                    _ema_legend_label = f"{_ema_name} ({_ema_latest})"
                    trend_fig.add_trace(go.Scatter(
                        x=trend_visible["Date"], y=trend_visible[_ema_name],
                        name=_ema_legend_label, mode="lines",
                        line=dict(color=trend_colors[_ema_name], width=1.55),
                        hovertemplate=f"%{{x|%d %b %Y}}<br>{_ema_name}: %{{y:,.2f}}<extra></extra>",
                    ))
                trend_fig.update_layout(
                    template="plotly_dark", height=320,
                    margin=dict(l=12, r=12, t=28, b=12),
                    hovermode="x unified",
                    xaxis=dict(
                        title=trend_x_title,
                        showgrid=False,
                        zeroline=False,
                        showline=True,
                        linecolor="rgba(148,163,184,.25)",
                        tickfont=dict(size=11),
                    ),
                    yaxis=dict(
                        title="Price",
                        showgrid=True,
                        gridcolor="rgba(148,163,184,.16)",
                        zeroline=False,
                        tickformat=",.0f",
                        tickfont=dict(size=11),
                    ),
                    legend=dict(
                        orientation="h", y=1.08, x=0,
                        font=dict(size=11),
                        bgcolor="rgba(0,0,0,0)",
                        itemwidth=55,
                    ),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                with trend_col:
                    st.plotly_chart(
                        trend_fig, use_container_width=True,
                        config={"displaylogo": False},
                        key=f"overview_regime_trend_chart_{trend_timeframe.lower()}",
                    )

                fear_col = st.container()
                with fear_col:
                    st.markdown("#### Fear & Greed")
                    fear_score = np.nan
                    fear_components = []
                    recent_rc = overview_rc.dropna(subset=["Close"]).copy()
                    if len(recent_rc) >= 20:
                        # RSI contribution: RSI 50 maps to neutral; 0..100 maps to the same scale.
                        rsi_series = recent_rc["RSI 14"] if "RSI 14" in recent_rc.columns else pd.Series(dtype=float)
                        rsi_series = pd.to_numeric(rsi_series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                        if rsi_series.empty:
                            # Calculate RSI directly from the returned close series if the indicator frame lacks RSI.
                            close_delta = pd.to_numeric(recent_rc["Close"], errors="coerce").diff()
                            close_gain = close_delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
                            close_loss = (-close_delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
                            close_rs = close_gain / close_loss.replace(0, np.nan)
                            fallback_rsi = (100 - 100 / (1 + close_rs)).replace([np.inf, -np.inf], np.nan).dropna()
                            if not fallback_rsi.empty:
                                rsi_series = fallback_rsi
                        if not rsi_series.empty:
                            fear_components.append((float(np.clip(rsi_series.iloc[-1], 0, 100)), 0.35))
                        # Trend contribution: close vs EMA 20 and EMA 50, mapped around neutral.
                        trend_parts = []
                        for ema_col in ["EMA 20", "EMA 50"]:
                            if ema_col in recent_rc.columns and pd.notna(recent_rc[ema_col].iloc[-1]) and recent_rc[ema_col].iloc[-1] != 0:
                                gap_pct = (float(recent_rc["Close"].iloc[-1]) / float(recent_rc[ema_col].iloc[-1]) - 1) * 100
                                trend_parts.append(float(np.clip(50 + gap_pct * 12, 0, 100)))
                        if trend_parts:
                            # Price vs EMA 20/50 contributes 25% to the proxy score.
                            fear_components.append((float(np.mean(trend_parts)), 0.25))
                        # Medium-term momentum: 20-session return mapped around neutral.
                        if len(recent_rc) >= 21 and recent_rc["Close"].iloc[-21] != 0:
                            ret20 = (float(recent_rc["Close"].iloc[-1]) / float(recent_rc["Close"].iloc[-21]) - 1) * 100
                            fear_components.append((float(np.clip(50 + ret20 * 8, 0, 100)), 0.15))
                        # India VIX: higher volatility tilts the proxy toward fear.
                        vix_frame = market_data.get("India VIX", pd.DataFrame())
                        vix_snap = quote_snapshot(vix_frame) if not vix_frame.empty else None
                        if vix_snap:
                            vix_value = float(vix_snap[0]["Close"])
                            # India VIX contributes 25% to the proxy score.
                            fear_components.append((float(np.clip(100 - vix_value * 3, 0, 100)), 0.25))
                        # Keep only finite, valid components. Missing/invalid inputs must not turn into a fake 0/100 reading.
                        fear_components = [
                            (float(value), float(weight))
                            for value, weight in fear_components
                            if pd.notna(value) and np.isfinite(float(value)) and 0 <= float(value) <= 100 and weight > 0
                        ]
                        if fear_components:
                            fear_weight = sum(weight for _, weight in fear_components)
                            if fear_weight > 0:
                                fear_score = sum(value * weight for value, weight in fear_components) / fear_weight
                                if not np.isfinite(fear_score):
                                    fear_score = np.nan
                    if pd.notna(fear_score):
                        fear_score = int(round(float(np.clip(fear_score, 0, 100))))
                        fear_label = "Extreme Fear" if fear_score < 20 else "Fear" if fear_score < 40 else "Neutral" if fear_score < 60 else "Greed" if fear_score < 80 else "Extreme Greed"
                        fear_color = "#ef4444" if fear_score < 20 else "#f97316" if fear_score < 40 else "#f59e0b" if fear_score < 60 else "#84cc16" if fear_score < 80 else "#16a34a"
                        fear_col.markdown(
                            f'<div style="display:inline-flex;align-items:center;gap:8px;margin:0 0 2px 0;'
                            f'padding:4px 10px;border:1px solid {fear_color};border-radius:20px;'
                            f'color:{fear_color};font-size:13px;font-weight:750;">{fear_label.upper()}'
                            f'<span style="color:#aeb6c2;font-weight:500;">· Market proxy</span></div>',
                            unsafe_allow_html=True,
                        )
                        # Compact centered sentiment word above the gauge, retaining the
                        # original dynamic fear_color rather than the oversized white sample.
                        fear_col.markdown(
                            f'<div style="text-align:center;color:{fear_color};font-size:30px;'
                            f'font-weight:700;line-height:1.1;margin:2px 0 0 0;">{fear_label.upper()}</div>',
                            unsafe_allow_html=True,
                        )
                        gauge_fig = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=fear_score,
                            domain={"x": [0, 1], "y": [0.08, 0.86]},
                            number={"font": {"size": 34, "color": fear_color}, "suffix": "/100"},
                            title={"text": ""},
                            gauge={
                                "axis": {"range": [0, 100], "tickmode": "array", "tickvals": [0, 20, 40, 60, 80, 100], "ticktext": ["0", "20", "40", "60", "80", "100"], "tickfont": {"size": 13}},
                                "bar": {"color": fear_color, "thickness": 0.22},
                                "bgcolor": "#11151d",
                                "borderwidth": 0,
                                "steps": [
                                    {"range": [0, 20], "color": "#7f1d1d"},
                                    {"range": [20, 40], "color": "#c2410c"},
                                    {"range": [40, 60], "color": "#b45309"},
                                    {"range": [60, 80], "color": "#4d7c0f"},
                                    {"range": [80, 100], "color": "#047857"},
                                ],
                                "threshold": {"line": {"color": "#e5e7eb", "width": 2}, "thickness": 0.8, "value": fear_score},
                            },
                        ))
                        gauge_fig.update_layout(template="plotly_dark", height=225, margin=dict(l=6, r=6, t=18, b=0), paper_bgcolor="rgba(0,0,0,0)")
                        fear_col.plotly_chart(gauge_fig, use_container_width=True, config={"displaylogo": False}, key="overview_fear_greed_gauge")

                    else:
                        fear_col.info("Fear & Greed proxy unavailable: insufficient indicator data.")
            
            
            

                @st.cache_data(ttl=21600, show_spinner=False)
                def _weekly_200_download(symbols):
                    """Fetch five years of weekly prices for a meaningful 200-week EMA."""
                    try:
                        return yf.download(list(symbols), period="5y", interval="1wk", group_by="ticker",
                                           auto_adjust=True, progress=False, threads=False)
                    except Exception:
                        return pd.DataFrame()

                def _weekly_200_metrics(raw, symbol):
                    try:
                        if isinstance(raw.columns, pd.MultiIndex):
                            if (symbol, "Close") in raw.columns:
                                close = raw[(symbol, "Close")].dropna()
                            elif ("Close", symbol) in raw.columns:
                                close = raw[("Close", symbol)].dropna()
                            else:
                                return np.nan
                        elif "Close" in raw.columns:
                            close = raw["Close"].dropna()
                        else:
                            return np.nan
                        close = close.sort_index()
                        if len(close) < 200:
                            return np.nan
                        ema = close.ewm(span=200, adjust=False, min_periods=200).mean().iloc[-1]
                        return ((float(close.iloc[-1]) / float(ema)) - 1) * 100 if pd.notna(ema) and float(ema) else np.nan
                    except Exception:
                        return np.nan

                def _weekly_200_status(distance):
                    if pd.isna(distance): return "Unavailable · need 200 weekly bars"
                    if distance < 0: return "Below weekly 200 EMA"
                    if distance < 3: return "Near · 0–3%"
                    if distance <= 8: return "Preferred · 3–8%"
                    if distance <= 12: return "Acceptable · 8–12%"
                    return "Extended · >12%"

                def _breadth_metrics_from_closes(close_map):
                    """Equal-weight constituent breadth; latest session vs five sessions earlier."""
                    a20, a50, p20, p50, positive, strong = [], [], [], [], [], []
                    for series in close_map.values():
                        try:
                            c = pd.to_numeric(series, errors="coerce").dropna().sort_index()
                            if len(c) < 55: continue
                            e20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
                            e50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
                            a20.append(float(c.iloc[-1] > e20.iloc[-1])); a50.append(float(c.iloc[-1] > e50.iloc[-1]))
                            p20.append(float(c.iloc[-6] > e20.iloc[-6])); p50.append(float(c.iloc[-6] > e50.iloc[-6]))
                            wr = (float(c.iloc[-1]) / float(c.iloc[-6]) - 1) * 100
                            positive.append(float(wr > 0)); strong.append(float(wr >= 1))
                        except Exception: continue
                    n = len(a20)
                    if not n: return {"Stocks measured":0,"Weekly positive breadth %":np.nan,"Weekly strong breadth %":np.nan,"Above 20 DMA %":np.nan,"Above 50 DMA %":np.nan,"20 DMA breadth change (pp)":np.nan,"50 DMA breadth change (pp)":np.nan}
                    return {"Stocks measured":n,"Weekly positive breadth %":float(np.mean(positive)*100),"Weekly strong breadth %":float(np.mean(strong)*100),"Above 20 DMA %":float(np.mean(a20)*100),"Above 50 DMA %":float(np.mean(a50)*100),"20 DMA breadth change (pp)":float((np.mean(a20)-np.mean(p20))*100),"50 DMA breadth change (pp)":float((np.mean(a50)-np.mean(p50))*100)}

                st.markdown("---")
                st.markdown("## NSE 500 · Relative Strength & Weinstein Stage Screener")
                st.caption("NSE 500 Weinstein stages, Stage 2 quality, and confirmed daily breakout watch.")
                render_nse500_screener()

                with st.expander("Canonical constituent diagnostics · parent-sector stock baskets", expanded=True):
                    st.markdown("""<div style="font-size:clamp(24px,3vw,34px);font-weight:850;background:linear-gradient(90deg,#38bdf8,#818cf8);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Canonical constituent diagnostics</div>""", unsafe_allow_html=True)
                    st.caption("Equal-weight parent-sector stock baskets from the canonical 221-stock F&O master. These returns, transitions and breadth measures are diagnostic confirmation only; they do not determine official parent-sector zones. Official sector-index classifications are displayed separately below. Microsector strength remains independently calculated from the canonical 221-stock, 54-microsector F&O master.")
                    sector_rows = []
                    rotation_rows = []
                    base_df = market_data["NIFTY 50"].copy()
                    if not base_df.empty:
                        base_df = base_df.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last").copy()
                        base_df["_day"] = pd.to_datetime(base_df["Date"]).dt.date
                        base_df = base_df.set_index("_day")["Close"]
                    canonical_sector_members = {}
                    for _row in CANONICAL_MICROSECTOR_MASTER[["Symbol", "Sector"]].drop_duplicates().itertuples(index=False):
                        canonical_sector_members.setdefault(str(_row.Sector), []).append(str(_row.Symbol) + ".NS")
                    canonical_sector_members = {
                        sector: tuple(sorted(set(tickers)))
                        for sector, tickers in canonical_sector_members.items()
                    }
                    sector_download_tickers = sorted({ticker for tickers in canonical_sector_members.values() for ticker in tickers})
                    @st.cache_data(ttl=900, show_spinner=False)
                    def _canonical_sector_close_download(symbols):
                        try:
                            return yf.download(list(symbols), period="6mo", interval="1d", group_by="ticker",
                                                auto_adjust=True, progress=False, threads=False)
                        except Exception:
                            return pd.DataFrame()
                    if st.button("↻ Refresh canonical sector data", key="refresh_canonical_sector_data"):
                        _canonical_sector_close_download.clear()
                    with st.spinner(f"Calculating {len(canonical_sector_members)} canonical sectors from {len(sector_download_tickers)} assigned constituents…"):
                        canonical_sector_raw = _canonical_sector_close_download(tuple(sector_download_tickers))
                    def _canonical_sector_close(symbol):
                        try:
                            if isinstance(canonical_sector_raw.columns, pd.MultiIndex):
                                if (symbol, "Close") in canonical_sector_raw.columns:
                                    return pd.to_numeric(canonical_sector_raw[(symbol, "Close")], errors="coerce").dropna()
                                if ("Close", symbol) in canonical_sector_raw.columns:
                                    return pd.to_numeric(canonical_sector_raw[("Close", symbol)], errors="coerce").dropna()
                            elif "Close" in canonical_sector_raw.columns and len(sector_download_tickers) == 1:
                                return pd.to_numeric(canonical_sector_raw["Close"], errors="coerce").dropna()
                        except Exception:
                            pass
                        return pd.Series(dtype=float)
                    benchmark_frame, benchmark_error = get_history("^NSEI", "6mo", "1d")
                    if not benchmark_frame.empty:
                        benchmark_frame = benchmark_frame.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last").copy()
                        benchmark_frame["_day"] = pd.to_datetime(benchmark_frame["Date"]).dt.date
                        canonical_benchmark = benchmark_frame.set_index("_day")["Close"]
                    else:
                        canonical_benchmark = pd.Series(dtype=float)
                    if canonical_benchmark.empty:
                        st.warning("NIFTY 50 benchmark history is unavailable. Canonical sector zones are withheld.")
                    elif not canonical_sector_raw.empty:
                        for sector, symbols in sorted(canonical_sector_members.items()):
                            close_columns = {}
                            for symbol in symbols:
                                close = _canonical_sector_close(symbol)
                                if len(close) >= 12:
                                    close = close.copy()
                                    close.index = pd.to_datetime(close.index).date
                                    close_columns[symbol] = close
                            if not close_columns:
                                continue
                            close_matrix = pd.DataFrame(close_columns).sort_index()
                            daily_returns = close_matrix.pct_change(fill_method=None)
                            min_coverage = max(3, int(np.ceil(len(symbols) * 0.50)))
                            coverage = daily_returns.notna().sum(axis=1)
                            equal_weight_return = daily_returns.mean(axis=1).where(coverage >= min_coverage)
                            sector_index = (1 + equal_weight_return.fillna(0)).cumprod() * 100
                            sector_index = sector_index.where(coverage >= min_coverage).dropna()
                            aligned = pd.concat([
                                sector_index.rename("sector"),
                                canonical_benchmark.rename("bench")
                            ], axis=1).dropna()
                            if len(aligned) < 64:
                                continue
                            rel1 = (aligned["sector"] / aligned["sector"].shift(21) - 1) - (aligned["bench"] / aligned["bench"].shift(21) - 1)
                            rel3 = (aligned["sector"] / aligned["sector"].shift(63) - 1) - (aligned["bench"] / aligned["bench"].shift(63) - 1)
                            zone_history = pd.Series(
                                [rotation_zone_from_relative_strength(a, b) for a, b in zip(rel1, rel3)],
                                index=aligned.index, dtype="object"
                            ).where(rel1.notna() & rel3.notna())
                            current_zone = str(zone_history.dropna().iloc[-1]) if not zone_history.dropna().empty else None
                            previous_zone = str(zone_history.dropna().iloc[-6]) if len(zone_history.dropna()) >= 6 else current_zone
                            zone_days, zone_entry_date = _zone_streak_details(zone_history)
                            def _relative_window(window):
                                sample = aligned.iloc[-min(window, len(aligned)):]
                                if len(sample) < 2:
                                    return np.nan
                                return ((sample["sector"].iloc[-1] / sample["sector"].iloc[0] - 1) -
                                        (sample["bench"].iloc[-1] / sample["bench"].iloc[0] - 1)) * 100
                            last_date = pd.to_datetime(aligned.index[-1]).strftime("%d %b %Y")
                            sector_perf = (aligned["sector"].iloc[-1] / aligned["sector"].iloc[-min(22, len(aligned))] - 1) * 100
                            benchmark_perf = (aligned["bench"].iloc[-1] / aligned["bench"].iloc[-min(22, len(aligned))] - 1) * 100
                            sector_rows.append({
                                "Sector": sector, "Zone entry date": zone_entry_date,
                                "Days in current zone": zone_days, "Current zone": current_zone,
                                "Constituents listed": len(symbols), "Constituents measured": len(close_columns),
                                "Minimum daily coverage": min_coverage, "Period return %": sector_perf,
                                "NIFTY 50 return %": benchmark_perf,
                                "Relative return vs NIFTY 50 (pp)": sector_perf - benchmark_perf,
                                # Compatibility alias for downstream sector export/confirmation consumers.
                                "Relative return vs NIFTY (pp)": sector_perf - benchmark_perf,
                                "1D vs NIFTY 50 (pp)": _relative_window(2),
                                "1W vs NIFTY 50 (pp)": _relative_window(6),
                                "3W vs NIFTY 50 (pp)": _relative_window(16),
                                "6W vs NIFTY 50 (pp)": _relative_window(31),
                                "MFI 14": np.nan, "Volume vs 20D avg": np.nan,
                                "Flow signal": "Unavailable · sector aggregate not calculated",
                                "Volume signal": "Unavailable · sector aggregate not calculated",
                                "Sector index vs Weekly 200 EMA (%)": np.nan,
                                "Weekly 200 EMA status": "Unavailable · stock-derived sector index",
                                "Institutional sector flow": "Unavailable · no verified sector-level feed",
                                "Last source bar": last_date,
                                **_breadth_metrics_from_closes(close_columns)
                            })
                            if current_zone:
                                rotation_rows.append({
                                    "Sector": sector, "Previous zone": previous_zone or current_zone,
                                    "Current zone": current_zone, "Days in current zone": zone_days,
                                    "Zone entry date": zone_entry_date,
                                    "Relative return vs NIFTY 50 (pp)": sector_perf - benchmark_perf,
                                    "Last source bar": last_date
                                })
                    _authoritative_sector_zone_map = {
                        str(item.get("Sector")): str(item.get("Current zone"))
                        for item in rotation_rows if item.get("Sector") and item.get("Current zone")
                    }
                    # Clear shared sector maps until official sector-index data is validated below.
                    # Canonical stock-derived sector diagnostics must never populate official sector state.
                    st.session_state["master_sector_rotation_zones"] = {}
                    st.session_state["master_sector_rotation_weekly_strength"] = {}
                    st.session_state["master_sector_rotation_asof"] = ""
                # Sector rotation uses equal-weight baskets built from the canonical F&O master.
                # Preserve the existing 20-session RS average and dual 5/10-session momentum rules.
                with st.expander("Canonical F&O sector rotation · PRIMARY sector-strength model", expanded=True):
                    st.caption(
                        "Each of the 11 supplied sectors is calculated from its own F&O stock basket. "
                        "The existing sector/NIFTY 50 relative-strength ratio, 20-session average, "
                        "and 5-session plus 10-session momentum rules are unchanged. Mixed momentum "
                        "holds the last confirmed zone."
                    )
                    if st.button("↻ Refresh canonical F&O sector data", key="refresh_official_sector_index_data"):
                        _canonical_sector_close_download.clear()
                    official_rows = []
                    if not canonical_sector_raw.empty and not canonical_benchmark.empty:
                        for _sector_name, _sector_symbols in sorted(canonical_sector_members.items()):
                            _rebased_members = []
                            for _ticker in _sector_symbols:
                                _close = _canonical_sector_close(_ticker)
                                _aligned_member = pd.concat(
                                    [_close.rename("stock"), canonical_benchmark.rename("bench")], axis=1
                                ).dropna().sort_index()
                                if len(_aligned_member) < 20:
                                    continue
                                _rebased_members.append(
                                    (_aligned_member["stock"] / _aligned_member["stock"].iloc[0] * 100).rename(_ticker)
                                )
                            if not _rebased_members:
                                continue
                            _sector_index = pd.concat(_rebased_members, axis=1).mean(axis=1).dropna()
                            official_aligned = pd.concat(
                                [_sector_index.rename("sector_index"), canonical_benchmark.rename("nifty50")],
                                axis=1
                            ).dropna().sort_index()
                            if len(official_aligned) < 20:
                                continue
                            rs_ratio = official_aligned["sector_index"] / official_aligned["nifty50"]
                            rs_average_20 = rs_ratio.rolling(20, min_periods=20).mean()
                            rs_momentum_5 = rs_ratio.pct_change(5) * 100
                            rs_momentum_10 = rs_ratio.pct_change(10) * 100
                            rs_vs_average = (rs_ratio / rs_average_20 - 1) * 100
                            rel_1m = (official_aligned["sector_index"] / official_aligned["sector_index"].shift(21) - 1) - (official_aligned["nifty50"] / official_aligned["nifty50"].shift(21) - 1)
                            rel_3m = (official_aligned["sector_index"] / official_aligned["sector_index"].shift(63) - 1) - (official_aligned["nifty50"] / official_aligned["nifty50"].shift(63) - 1)
                            zone_values = []
                            last_confirmed_zone = None
                            for _above_average, _mom5, _mom10 in zip(rs_ratio >= rs_average_20, rs_momentum_5, rs_momentum_10):
                                if pd.isna(_above_average) or pd.isna(_mom5) or pd.isna(_mom10):
                                    zone_values.append(None)
                                    continue
                                if _mom5 > 0 and _mom10 > 0:
                                    last_confirmed_zone = "Leading" if _above_average else "Improving"
                                elif _mom5 < 0 and _mom10 < 0:
                                    last_confirmed_zone = "Weakening" if _above_average else "Lagging"
                                zone_values.append(last_confirmed_zone)
                            zone_history = pd.Series(zone_values, index=official_aligned.index, dtype="object")
                            valid_zone_history = zone_history.dropna()
                            if valid_zone_history.empty:
                                continue
                            zone = str(valid_zone_history.iloc[-1])
                            days_in_zone, zone_entry = _zone_streak_details(zone_history)
                            official_rows.append({
                                "Sector": _sector_name,
                                "Canonical parent sector": _sector_name,
                                "Official index": "Equal-weight F&O basket",
                                "Stocks in basket": len(_sector_symbols),
                                "RS vs 20-session average (%)": float(rs_vs_average.iloc[-1]) if pd.notna(rs_vs_average.iloc[-1]) else np.nan,
                                "5-session RS momentum (%)": float(rs_momentum_5.iloc[-1]) if pd.notna(rs_momentum_5.iloc[-1]) else np.nan,
                                "10-session RS momentum (%)": float(rs_momentum_10.iloc[-1]) if pd.notna(rs_momentum_10.iloc[-1]) else np.nan,
                                "1M relative strength vs NIFTY 50 (pp)": float(rel_1m.iloc[-1] * 100) if pd.notna(rel_1m.iloc[-1]) else np.nan,
                                "3M relative strength vs NIFTY 50 (pp)": float(rel_3m.iloc[-1] * 100) if pd.notna(rel_3m.iloc[-1]) else np.nan,
                                "Official index zone": zone,
                                "Official zone entry date": zone_entry,
                                "Official days in current zone": days_in_zone,
                                "Last common session": pd.to_datetime(official_aligned.index[-1]).strftime("%d %b %Y"),
                            })
                    if official_rows:
                        official_index_board = pd.DataFrame(official_rows)
                        _official_sector_zone_map = {str(item["Sector"]): str(item["Official index zone"]) for item in official_rows}
                        _official_sector_strength_map = {str(item["Sector"]): float(item["1M relative strength vs NIFTY 50 (pp)"]) for item in official_rows if pd.notna(item.get("1M relative strength vs NIFTY 50 (pp)"))}
                        st.session_state["master_sector_rotation_zones"] = _official_sector_zone_map
                        st.session_state["master_sector_rotation_weekly_strength"] = _official_sector_strength_map
                        st.session_state["master_sector_rotation_asof"] = max(str(item.get("Last common session", "")) for item in official_rows)
                        official_zone_order = ["Leading", "Improving", "Weakening", "Lagging"]
                        official_zone_cols = st.columns(4)
                        official_zone_colors = {"Leading": "#198754", "Improving": "#2864c5", "Weakening": "#b45309", "Lagging": "#dc3545"}
                        for zone_col, zone_name in zip(official_zone_cols, official_zone_order):
                            zone_data = official_index_board[official_index_board["Official index zone"] == zone_name].sort_values("1M relative strength vs NIFTY 50 (pp)", ascending=False)
                            with zone_col:
                                st.markdown(f'<div style="font-weight:800;color:{official_zone_colors[zone_name]};">{zone_name.upper()} · {len(zone_data)}</div>', unsafe_allow_html=True)
                                if zone_data.empty:
                                    st.caption("—")
                                else:
                                    for _, zone_item in zone_data.iterrows():
                                        st.markdown(f'**{html.escape(str(zone_item["Sector"]))}**  <span style="font-size:12px;">{zone_item["1M relative strength vs NIFTY 50 (pp)"]:+.2f} pp</span>', unsafe_allow_html=True)
                        st.dataframe(_style_rotation_table(official_index_board.sort_values(["Official index zone", "1M relative strength vs NIFTY 50 (pp)"], ascending=[True, False])), use_container_width=True, hide_index=True)
                        st.caption("Zone rule is unchanged: RS ratio above its 20-session average with both 5D and 10D momentum positive = Leading; above average with both negative = Weakening; below average with both positive = Improving; below average with both negative = Lagging. Mixed/flat momentum holds the previous confirmed zone.")
                    else:
                        st.warning("Insufficient F&O sector-basket or NIFTY 50 history for the existing 20-session RS and dual-momentum classification. No sector zones are inferred.")

                if sector_rows:
                    sector_board = pd.DataFrame(sector_rows)
                    sector_period = st.segmented_control(
                        "Rank sector relative strength by period",
                        ["1D", "1W", "3W", "6W"], default="1W",
                        key="sector_rotation_period",
                    )
                    sector_metric = {"1D": "1D vs NIFTY 50 (pp)", "1W": "1W vs NIFTY 50 (pp)",
                                     "3W": "3W vs NIFTY 50 (pp)", "6W": "6W vs NIFTY 50 (pp)"}[sector_period]
                    sector_board = sector_board.dropna(subset=[sector_metric]).sort_values(sector_metric, ascending=False)
                    rising_sectors = sector_board.head(5)
                    falling_sectors = sector_board.tail(5).sort_values(sector_metric)
                    st.markdown("### Canonical constituent diagnostics · Where stock baskets are moving")
                    st.caption(f"Equal-weight canonical constituent returns versus NIFTY 50 · {sector_period} window · diagnostic only; not the official sector-index strength ranking")
                    climb_col, fall_col = st.columns(2, gap="medium")
                    for board_col, board_title, board_data, board_color in [
                        (climb_col, "CLIMBERS", rising_sectors, "#329b72"),
                        (fall_col, "FALLERS", falling_sectors, "#c56b72"),
                    ]:
                        with board_col:
                            st.markdown(f'<div style="font-size:12px;font-weight:800;letter-spacing:1px;color:{board_color};margin:4px 0 8px;">{board_title}</div>', unsafe_allow_html=True)
                            for rank_no, (_, sector_item) in enumerate(board_data.iterrows(), 1):
                                score = float(sector_item[sector_metric])
                                st.markdown(
                                    f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:10px 9px;border-bottom:1px solid rgba(130,145,135,.25);">'
                                    f'<b>{rank_no}. {html.escape(str(sector_item["Sector"]))}</b>'
                                    f'<span style="font-weight:800;color:{board_color};">{score:+.2f} pp</span></div>',
                                    unsafe_allow_html=True,
                                )
                if rotation_rows:
                    zone_colors = {"Leading": "#198754", "Weakening": "#b45309", "Improving": "#2864c5", "Lagging": "#dc3545"}
                    zone_order = {"Leading": 0, "Improving": 1, "Weakening": 2, "Lagging": 3}
                    for item in rotation_rows:
                        item["Changed this week"] = item["Previous zone"] != item["Current zone"]
                        item["Signal"] = f'{item["Previous zone"]} → {item["Current zone"]}' if item["Changed this week"] else f'{item["Current zone"]} · holding'
                    top_rotation_signals = sorted(
                        rotation_rows,
                        key=lambda x: (
                            not x["Changed this week"], zone_order.get(x["Current zone"], 4),
                            -float(x.get("Relative return vs NIFTY 50 (pp)", -999))
                        )
                    )[:6]
                    st.markdown("### Canonical constituent-sector transitions · diagnostic")
                    st.caption("These transitions describe canonical stock-derived parent-sector diagnostics only. Official sector-index zones are shown in the primary model below.")
                    pills = []
                    for item in top_rotation_signals:
                        sector_name = item["Sector"]
                        transition = item["Signal"]
                        color = zone_colors.get(item["Current zone"], "#64748b")
                        stamp = item["Last source bar"]
                        pills.append(
                            f'<div style="display:inline-flex;flex-wrap:wrap;align-items:center;gap:10px;'
                            f'border:2px solid {color}55;border-radius:999px;background:rgba(255,255,255,.025);'
                            f'padding:10px 18px;margin:0 8px 8px 0;font-size:clamp(14px,1.5vw,19px);font-weight:650;">'
                            f'<span style="color:var(--text-color);">{html.escape(sector_name)}</span>'
                            f'<span style="color:{color};">{html.escape(transition)}</span>'
                            f'<span style="font-size:11px;font-weight:400;opacity:.7;">{html.escape(stamp)}</span></div>'
                        )
                    st.markdown('<div style="background:rgba(80,120,200,.07);border-radius:24px;padding:18px;">' + "".join(pills) + '</div>', unsafe_allow_html=True)
                    with st.expander("View all current rotation zones", expanded=False):
                        current_zones = sorted(rotation_rows, key=lambda x: (zone_order.get(x["Current zone"], 4), -float(x.get("Relative return vs NIFTY 50 (pp)", -999))))
                        current_zones = pd.DataFrame(current_zones)[["Sector", "Zone entry date", "Days in current zone", "Previous zone", "Current zone", "Signal", "Relative return vs NIFTY 50 (pp)", "Last source bar"]]
                        st.dataframe(_style_rotation_table(pd.DataFrame(current_zones), zone_columns=("Previous zone", "Current zone"), transition_columns=("Signal",)), use_container_width=True, hide_index=True)
                else:
                    st.warning("Insufficient NIFTY 50 benchmark or constituent history for canonical sector rotation. No sector zones have been substituted.")
        
                # Constituent stock-level rotation for each conventional NSE sector.
                # All sector stock lists are generated from the single F&O master.
                SECTOR_STOCKS = {
                    str(sector): sorted(group["Yahoo_Symbol"].astype(str).unique().tolist())
                    for sector, group in CANONICAL_MICROSECTOR_MASTER.groupby("Sector", sort=True)
                }
                # Breadth is calculated from the same canonical sector members and close series
                # used above for sector rotation. This keeps all 19 parent sectors aligned.
                sector_breadth_columns = [
                    "Stocks measured", "Weekly positive breadth %", "Weekly strong breadth %",
                    "Above 20 DMA %", "Above 50 DMA %",
                    "20 DMA breadth change (pp)", "50 DMA breadth change (pp)"
                ]
                sector_breadth_df = (
                    pd.DataFrame(sector_rows)[["Sector"] + sector_breadth_columns].copy()
                    if sector_rows else pd.DataFrame(columns=["Sector"] + sector_breadth_columns)
                )
                if not sector_breadth_df.empty:
                    st.subheader("Sector participation breadth · weekly improvement")
                    st.caption("Equal-weight canonical sector constituents. Weekly positive = return above 0%; weekly strong = return at least +1%. DMA breadth changes compare the latest session with five sessions earlier. These are confirmation metrics, not changes to rotation scores.")
                    st.markdown("**Visual ranking · sectors with improving breadth**")
                    breadth_rank = sector_breadth_df.copy()
                    breadth_rank["Breadth improvement score (pp)"] = breadth_rank[["20 DMA breadth change (pp)", "50 DMA breadth change (pp)"]].mean(axis=1)
                    breadth_rank = breadth_rank.dropna(subset=["Breadth improvement score (pp)"]).sort_values("Breadth improvement score (pp)", ascending=False).head(8)
                    if not breadth_rank.empty:
                        breadth_chart = px.bar(
                            breadth_rank.sort_values("Breadth improvement score (pp)", ascending=True),
                            x=["20 DMA breadth change (pp)", "50 DMA breadth change (pp)"],
                            y="Sector", orientation="h", barmode="group",
                            title="Change in constituent participation · latest session vs five sessions earlier",
                            labels={"value":"Breadth change (percentage points)", "variable":"Breadth measure"},
                            template="plotly_white",
                            color_discrete_sequence=["#16a085", "#3b82f6"],
                        )
                        breadth_chart.add_vline(x=0, line_color="#64748b", line_dash="dash")
                        breadth_chart.update_layout(height=max(340, 48 * len(breadth_rank)), margin=dict(l=8,r=12,t=55,b=35), legend_title_text="", yaxis_title="", xaxis_title="Change in breadth (percentage points)")
                        st.plotly_chart(breadth_chart, use_container_width=True, config={"displaylogo":False}, key="sector_breadth_improvement_ranking")
                        st.caption("Ranked by the average of 20 DMA and 50 DMA breadth changes. Positive bars indicate more constituents above the moving average than five sessions earlier; negative bars indicate deterioration. This ranking is a separate confirmation, not part of the existing sector score.")
                    else:
                        st.info("Insufficient constituent history to rank breadth improvement.")
                    st.markdown("**Top five · improving breadth detail**")
                    st.dataframe(breadth_rank.sort_values("Breadth improvement score (pp)", ascending=False).head(5), use_container_width=True, hide_index=True)
                    st.markdown("**All sectors · participation snapshot**")
                    st.dataframe(sector_breadth_df.sort_values("Weekly positive breadth %", ascending=False), use_container_width=True, hide_index=True)
                with st.expander("Sector constituent stocks · stock-level rotation and transitions", expanded=True):
                    sector_choice = st.selectbox("Choose sector to inspect its stocks", sorted(SECTOR_STOCKS.keys()), key="sector_stock_rotation_choice")
                    sector_symbols = SECTOR_STOCKS[sector_choice]
                    sector_stock_tickers = tuple(sorted(set(sector_symbols + ["^NSEI"])))
                    @st.cache_data(ttl=900, show_spinner=False)
                    def _sector_stock_download(symbols):
                        try:
                            return yf.download(list(symbols), period="1y", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=False)
                        except Exception:
                            return pd.DataFrame()
                    if st.button("↻ Refresh sector constituent data", key="refresh_sector_constituents"):
                        _sector_stock_download.clear()
                    with st.spinner(f"Fetching constituent history for {sector_choice}…"):
                        sector_raw = _sector_stock_download(sector_stock_tickers)
                    def _sector_stock_close(symbol):
                        try:
                            if isinstance(sector_raw.columns, pd.MultiIndex):
                                if (symbol, "Close") in sector_raw.columns:
                                    return sector_raw[(symbol, "Close")].dropna()
                                if ("Close", symbol) in sector_raw.columns:
                                    return sector_raw[("Close", symbol)].dropna()
                            elif symbol == sector_stock_tickers[0] and "Close" in sector_raw.columns:
                                return sector_raw["Close"].dropna()
                        except Exception:
                            pass
                        return pd.Series(dtype=float)
                    sector_bench = _sector_stock_close("^NSEI")
                    constituent_rows = []
                    constituent_transitions = []
                    for symbol in sector_symbols:
                        close = _sector_stock_close(symbol)
                        if len(close) < 60 or len(sector_bench) < 60:
                            continue
                        close = close.sort_index()
                        aligned_stock = pd.concat([close.rename("stock"), sector_bench.rename("bench")], axis=1).dropna()
                        if len(aligned_stock) < 60:
                            continue
                        def _stock_rotation_zone(position):
                            return relative_rotation_zone(aligned_stock, position)
                        current_stock_zone = _stock_rotation_zone(len(aligned_stock)-1)
                        prior_stock_zone = _stock_rotation_zone(len(aligned_stock)-6) if len(aligned_stock) >= 27 else None
                        stock_zone_history = pd.Series(
                            [_stock_rotation_zone(pos) for pos in range(len(aligned_stock))],
                            index=aligned_stock.index,
                        ) if len(aligned_stock) >= 64 else pd.Series(dtype="object")
                        stock_zone_days, stock_zone_entry = _zone_streak_details(stock_zone_history)
                        last_close = float(close.iloc[-1])
                        previous_close = float(close.iloc[-2])
                        ema50 = close.ewm(span=50, adjust=False, min_periods=50).mean().iloc[-1]
                        rel1_now = (aligned_stock["stock"].iloc[-1] / aligned_stock["stock"].iloc[-22] - 1) * 100 - (aligned_stock["bench"].iloc[-1] / aligned_stock["bench"].iloc[-22] - 1) * 100
                        rel3_now = (aligned_stock["stock"].iloc[-1] / aligned_stock["stock"].iloc[-min(64,len(aligned_stock))] - 1) * 100 - (aligned_stock["bench"].iloc[-1] / aligned_stock["bench"].iloc[-min(64,len(aligned_stock))] - 1) * 100
                        change = f"{prior_stock_zone} → {current_stock_zone}" if prior_stock_zone and current_stock_zone and prior_stock_zone != current_stock_zone else "No zone change"
                        if prior_stock_zone and current_stock_zone and prior_stock_zone != current_stock_zone:
                            constituent_transitions.append({"Stock":symbol.replace(".NS",""),"Transition":change})
                        constituent_rows.append({"Stock":symbol.replace(".NS",""),"Microsector":CANONICAL_MICROSECTOR_SYMBOL_MAP.get(symbol.replace(".NS","").upper(), "Not in F&O master"),"Zone entry date":stock_zone_entry or "—","Days in current zone":stock_zone_days if stock_zone_days else "Insufficient history","Rotation zone":current_stock_zone,"Zone change (5 sessions)":change,"1D %":(last_close/previous_close-1)*100 if previous_close else np.nan,"1M %":(last_close/float(close.iloc[-min(22,len(close))])-1)*100,"3M %":(last_close/float(close.iloc[-min(64,len(close))])-1)*100,"1M vs NIFTY 50 (pp)":rel1_now,"3M vs NIFTY 50 (pp)":rel3_now,"Above 50 EMA":bool(last_close>ema50) if pd.notna(ema50) else "Insufficient history"})
                    if constituent_rows:
                        constituent_df = pd.DataFrame(constituent_rows)
                        st.caption(f"{sector_choice} · {len(constituent_df)} of {len(sector_symbols)} mapped constituents with usable price history. Stock zones compare relative 1M and 3M returns against NIFTY 50.")
                        counts = constituent_df["Rotation zone"].value_counts()
                        zcols = st.columns(4)
                        zcolors = {"Leading":"#198754","Improving":"#2864c5","Weakening":"#c27c16","Lagging":"#c92a2a"}
                        for zi, zname in enumerate(["Leading","Improving","Weakening","Lagging"]):
                            with zcols[zi]:
                                st.metric(zname, int(counts.get(zname,0)))
                        st.dataframe(_style_rotation_table(constituent_df.sort_values(["Rotation zone","3M vs NIFTY 50 (pp)"],ascending=[True,False]), zone_columns=("Rotation zone",), transition_columns=("Zone change (5 sessions)",)),use_container_width=True,hide_index=True)
                        st.markdown("**Stocks changing rotation zone over the latest five available sessions**")
                        if constituent_transitions:
                            st.dataframe(_style_rotation_table(pd.DataFrame(constituent_transitions), transition_columns=("Transition",)),use_container_width=True,hide_index=True)
                        else:
                            st.info("No constituent stock zone changes detected over the latest five available sessions.")
                        st.markdown("**Strongest stocks in this sector**")
                        st.dataframe(_style_rotation_table(constituent_df.sort_values("3M vs NIFTY 50 (pp)",ascending=False).head(5)[["Stock","Microsector","Rotation zone","1D %","1M %","3M %","1M vs NIFTY 50 (pp)","3M vs NIFTY 50 (pp)"]], zone_columns=("Rotation zone",)),use_container_width=True,hide_index=True)
                    else:
                        st.warning("No constituent price history returned for this sector. No sample values are shown.")
        
                if sector_rows:
                    sec = pd.DataFrame(sector_rows).sort_values("Relative return vs NIFTY (pp)", ascending=False)
                    st.dataframe(sec, use_container_width=True, hide_index=True)


                    sector_export = sec.copy()
                    st.download_button(
                        "⬇ Download Sector Rotation CSV",
                        sector_export.to_csv(index=False).encode("utf-8-sig"),
                        file_name="sector_rotation_dashboard.csv", mime="text/csv", key="download_sector_rotation_csv"
                    )
                    fpi_frame, fpi_period, fpi_url, fpi_error = fetch_latest_fpi_sector_report()
                    # Explicit crosswalk from NSDL/BSE industry categories to the dashboard's
                    # existing broad sector baskets. This is a separate confirmation overlay;
                    # it never contributes to the existing rotation score or zone.
                    fpi_sector_crosswalk = {
                        "IT": ["Information Technology"],
                        "Auto": ["Automobile and Auto Components"],
                        "Realty": ["Realty"],
                        "Consumption": ["Consumer Durables", "Consumer Services", "Fast Moving Consumer Goods"],
                        "Infrastructure": ["Capital Goods", "Construction", "Construction Materials"],
                        "Financial Services": ["Financial Services"],
                        "Pharma": ["Healthcare"],
                        "Metal": ["Metals & Mining"],
                        "FMCG": ["Fast Moving Consumer Goods"],
                        "Energy": ["Oil, Gas & Consumable Fuels", "Power", "Utilities"],
                        "Media": ["Media, Entertainment & Publication"],
                    }
                    fpi_by_industry = {}
                    if not fpi_frame.empty and {"NSDL sector", "FPI net equity investment (₹ crore)"}.issubset(fpi_frame.columns):
                        fpi_by_industry = dict(zip(fpi_frame["NSDL sector"].astype(str), pd.to_numeric(fpi_frame["FPI net equity investment (₹ crore)"], errors="coerce")))
                    mapped_rows = []
                    for terminal_sector, nsdl_names in fpi_sector_crosswalk.items():
                        found = [(name, fpi_by_industry[name]) for name in nsdl_names if name in fpi_by_industry and pd.notna(fpi_by_industry[name])]
                        mapped_rows.append({
                            "Sector": terminal_sector,
                            "Mapped NSDL industries": ", ".join(name for name, _ in found) if found else "No direct mapping",
                            "FPI net flow (₹ Cr)": sum(float(value) for _, value in found) if found else np.nan,
                            "FPI flow signal": ("Net inflow" if sum(float(value) for _, value in found) > 0 else "Net outflow" if sum(float(value) for _, value in found) < 0 else "Flat") if found else "Unavailable",
                        })
                    fpi_mapped = pd.DataFrame(mapped_rows)
                    st.markdown("### Confirmation layer · MFI, volume and institutional activity")
                    st.caption("MFI uses sector-index OHLCV where supplied. Volume compares the latest bar with the prior 20-session average. NSDL FPI is fortnightly equity net investment, mapped to broad dashboard sectors as a separate confirmation only. No DII sector flow is inferred. None of these fields changes the existing rotation ranking.")
                    confirmation_view = sec[["Sector", "MFI 14", "Volume vs 20D avg", "Flow signal", "Volume signal", "Last source bar"]].copy()
                    confirmation_view = confirmation_view.merge(fpi_mapped[["Sector", "FPI net flow (₹ Cr)", "FPI flow signal"]], on="Sector", how="left")
                    confirmation_cols = ["Sector", "MFI 14", "Volume vs 20D avg", "Flow signal", "Volume signal", "FPI net flow (₹ Cr)", "FPI flow signal", "Last source bar"]
                    st.dataframe(_style_rotation_table(confirmation_view[confirmation_cols].sort_values("MFI 14", ascending=False, na_position="last")), use_container_width=True, hide_index=True)
                    with st.expander("Official FPI sector investment · NSDL", expanded=True):
                        if not fpi_frame.empty:
                            st.caption(f"Official fortnightly FPI equity net investment · report period: {fpi_period} · source: NSDL. Values are ₹ crore; positive = net investment, negative = net withdrawal.")
                            st.dataframe(_style_rotation_table(fpi_frame.sort_values("FPI net equity investment (₹ crore)", ascending=False)), use_container_width=True, hide_index=True)
                            st.markdown(f"[Open original NSDL report]({fpi_url})")
                            st.markdown("**Mapped dashboard-sector view**")
                            st.dataframe(_style_rotation_table(fpi_mapped), use_container_width=True, hide_index=True)
                        else:
                            st.warning(f"Official FPI sector report could not be parsed: {fpi_error or 'No report data returned'}. Existing rotation scores are unaffected.")
                            st.markdown(f"[Open NSDL official FPI report archive]({fpi_url})")
                        st.caption("Crosswalk note: broad baskets may combine several NSDL industries. PSU Bank is not separately disclosed by NSDL, and DII sector flows are not present in this FPI report. Unmapped micro-industries must remain unavailable rather than inherit a misleading parent value.")
                    with st.expander("Institutional flow data sources · official reports", expanded=False):
                        st.caption("These are separate source feeds with different reporting frequencies. They are not combined into a single daily sector-flow figure.")
                        st.markdown("- **FPI sector allocation · fortnightly:** [NSDL sector-wise FPI report](https://www.fpi.nsdl.co.in/web/Reports/FPI_Fortnightly_Selection.aspx) · [CDSL FPI reports](https://www.cdslindia.com/Publications/ForeignPortInvestor.html)")
                        st.markdown("- **Domestic mutual-fund holdings · monthly/periodic:** [AMFI portfolio disclosures](https://www.amfiindia.com/online-center/portfolio-disclosure) · changes in holdings are an allocation proxy, not direct DII net purchases.")
                        st.markdown("- **Daily aggregate FII/FPI and DII activity:** [NSE FII/DII reports](https://www.nseindia.com/reports/fii-dii) · market-wide totals only, not sector-wise flows.")
                        st.info("Next integration step: import and validate the official NSDL/CDSL sector report and AMFI portfolio files. Until their formats and dates are verified, sector-level institutional flow remains Unavailable rather than being estimated or fabricated.")
                    # Follow the same period selected for the climbers/fallers board above.
                    chart_metric = sector_metric
                    chart_period_label = {"1D": "1-day", "1W": "1-week", "3W": "3-week", "6W": "6-week"}[sector_period]
                    chart_sec = sec.dropna(subset=[chart_metric]).copy()
                    chart_sec["Direction"] = np.where(chart_sec[chart_metric] >= 0, "Outperforming", "Underperforming")
                    if not chart_sec.empty:
                        fig = px.bar(
                            chart_sec.sort_values(chart_metric),
                            x=chart_metric,
                            y="Sector",
                            color="Direction",
                            color_discrete_map={"Outperforming":"#22c55e","Underperforming":"#ef4444"},
                            orientation="h",
                            template="plotly_dark",
                            title=f"{chart_period_label} sector relative performance vs NIFTY 50",
                            labels={chart_metric: f"{chart_period_label} relative return vs NIFTY 50 (percentage points)"}
                        )
                        fig.update_layout(height=440, yaxis_title="Sector", xaxis_title=f"{chart_period_label} relative return vs NIFTY 50 (pp)")
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.warning(f"No overlapping {chart_period_label} sector and NIFTY 50 data is available for the bar chart.")
                else:
                    st.warning("No sector index series were returned by the public source. No values have been substituted.")
        
                with st.expander("Micro Sector Rotation", expanded=False):
                    st.markdown("""<div style="font-size:clamp(24px,3vw,34px);font-weight:850;background:linear-gradient(90deg,#a78bfa,#ec4899);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Micro Sector Rotation</div>""", unsafe_allow_html=True)
                    st.caption("Explore leading, improving, weakening and lagging micro industries, compare their strength against NIFTY 50, and drill down to constituent stocks.")
                    st.caption("Custom equal-weight stock baskets · ranks combine 1M/3M/6M returns and 50-EMA breadth. Weekly 200 EMA proximity is a separate confirmation layer and does not change the existing Score or Zone. Uses five years of weekly prices; unavailable if fewer than 200 weekly bars exist. Public prices may be delayed. This is a research tool, not investment advice.")
                    if CANONICAL_MICROSECTOR_LOAD_ERROR:
                        st.error(f"Canonical microsector baskets could not be loaded; no legacy basket results are substituted. Details: {CANONICAL_MICROSECTOR_LOAD_ERROR}")
                    else:
                        st.caption(
                            f"F&O CANONICAL TAXONOMY · {CANONICAL_MICROSECTOR_METADATA.get('master_stocks', 0)} stocks · "
                            f"{CANONICAL_MICROSECTOR_METADATA.get('sectors', 0)} sectors · "
                            f"{CANONICAL_MICROSECTOR_METADATA.get('canonical_microsectors', 0)} microsectors. "
                            "All stock classifications come directly from the final uploaded master. "
                            f"{CANONICAL_MICROSECTOR_METADATA.get('draft_assignments', 0)} source assignments are supplied by the uploaded F&O master. "
                            "Price-history availability is validated separately at runtime. Single-stock microsectors are stock-level proxies."
                        )
                    micro_tickers = sorted({ticker for _, tickers in MICRO_SECTORS.values() for ticker in tickers} | {"^NSEI"})
                    @st.cache_data(ttl=900, show_spinner=False)
                    def _micro_sector_download(symbols):
                        try:
                            raw = yf.download(list(symbols), period="1y", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=False)
                            return raw
                        except Exception:
                            return pd.DataFrame()
                    if st.button("↻ Refresh micro-sector data", key="refresh_micro_sector_data"):
                        _micro_sector_download.clear()
                    with st.spinner(f"Fetching daily prices for {len(micro_tickers)-1} listed constituents…"):
                        micro_raw = _micro_sector_download(tuple(micro_tickers))
                    micro_weekly_raw = _weekly_200_download(tuple(micro_tickers))
                    def _micro_close(symbol):
                        try:
                            if isinstance(micro_raw.columns, pd.MultiIndex):
                                if (symbol, "Close") in micro_raw.columns:
                                    return micro_raw[(symbol, "Close")].dropna()
                                if ("Close", symbol) in micro_raw.columns:
                                    return micro_raw[("Close", symbol)].dropna()
                                return pd.Series(dtype=float)
                            if symbol == micro_tickers[0] and "Close" in micro_raw.columns:
                                return micro_raw["Close"].dropna()
                        except Exception:
                            pass
                        return pd.Series(dtype=float)
                    bench = _micro_close("^NSEI")
                    if bench.empty:
                        st.warning("NIFTY 50 benchmark history is unavailable. Relative rotation scores are withheld until benchmark data is available.")
                    micro_rows = []
                    micro_stock_export_rows = []
                    micro_histories = {}
                    if not micro_raw.empty:
                        for micro_name, (micro_group, symbols) in MICRO_SECTORS.items():
                            constituent_returns = []
                            constituent_breadth = []
                            constituent_series = []
                            constituent_mfi = []
                            constituent_volume_ratio = []
                            weekly_200_distances = []
                            micro_breadth_closes = {}
                            for symbol in symbols:
                                close = _micro_close(symbol)
                                if len(close) < 60:
                                    continue
                                close = close.sort_index()
                                micro_breadth_closes[symbol] = close
                                last = float(close.iloc[-1])
                                ret1d = (last / float(close.iloc[-2]) - 1) * 100 if len(close) >= 2 else np.nan
                                ret1w = (last / float(close.iloc[-min(6, len(close))]) - 1) * 100
                                ret1 = (last / float(close.iloc[-min(22, len(close))]) - 1) * 100
                                ret3 = (last / float(close.iloc[-min(64, len(close))]) - 1) * 100
                                ret6 = (last / float(close.iloc[-min(127, len(close))]) - 1) * 100
                                ret1y = (last / float(close.iloc[0]) - 1) * 100
                                ema50 = close.ewm(span=50, adjust=False, min_periods=50).mean()
                                stock_confirmation = {}
                                try:
                                    if isinstance(micro_raw.columns, pd.MultiIndex) and (symbol, "High") in micro_raw.columns:
                                        stock_ohlcv = micro_raw[symbol].rename_axis("Date").reset_index()
                                    elif isinstance(micro_raw.columns, pd.MultiIndex) and ("High", symbol) in micro_raw.columns:
                                        stock_ohlcv = micro_raw.xs(symbol, axis=1, level=1).rename_axis("Date").reset_index()
                                    else:
                                        stock_ohlcv = pd.DataFrame()
                                    stock_confirmation = _mfi_volume_confirmation(stock_ohlcv)
                                    if pd.notna(stock_confirmation["MFI 14"]):
                                        constituent_mfi.append(stock_confirmation["MFI 14"])
                                    if pd.notna(stock_confirmation["Volume vs 20D avg"]):
                                        constituent_volume_ratio.append(stock_confirmation["Volume vs 20D avg"])
                                except Exception:
                                    pass
                                weekly_200_gap = _weekly_200_metrics(micro_weekly_raw, symbol)
                                if pd.notna(weekly_200_gap):
                                    weekly_200_distances.append(float(weekly_200_gap))
                                daily_200_ema = close.ewm(span=200, adjust=False, min_periods=200).mean()
                                daily_200_gap = ((last / float(daily_200_ema.iloc[-1])) - 1) * 100 if len(daily_200_ema) and pd.notna(daily_200_ema.iloc[-1]) else np.nan
                                daily_200_cross = bool(len(close) >= 201 and pd.notna(daily_200_ema.iloc[-2]) and close.iloc[-2] <= daily_200_ema.iloc[-2] and last > daily_200_ema.iloc[-1])
                                daily_200_signal = "Fresh cross above" if daily_200_cross else "Above 200 EMA · 0–3%" if pd.notna(daily_200_gap) and 0 < daily_200_gap <= 3 else "Outside scan"
                                weekly_200_cross = False
                                try:
                                    weekly_close = micro_weekly_raw[(symbol, "Close")].dropna() if isinstance(micro_weekly_raw.columns, pd.MultiIndex) and (symbol, "Close") in micro_weekly_raw.columns else micro_weekly_raw[("Close", symbol)].dropna() if isinstance(micro_weekly_raw.columns, pd.MultiIndex) and ("Close", symbol) in micro_weekly_raw.columns else pd.Series(dtype=float)
                                    weekly_ema200 = weekly_close.ewm(span=200, adjust=False, min_periods=200).mean()
                                    weekly_200_cross = bool(len(weekly_close) >= 201 and pd.notna(weekly_ema200.iloc[-2]) and weekly_close.iloc[-2] <= weekly_ema200.iloc[-2] and weekly_close.iloc[-1] > weekly_ema200.iloc[-1])
                                except Exception:
                                    pass
                                weekly_200_signal = "Fresh cross above" if weekly_200_cross else "Above 200 EMA · 0–3%" if pd.notna(weekly_200_gap) and 0 < weekly_200_gap <= 3 else "Outside scan"
                                stock_aligned_export = pd.concat([close.rename("stock"), bench.rename("bench")], axis=1).dropna() if not bench.empty else pd.DataFrame()
                                rel1_export = ((stock_aligned_export["stock"].iloc[-1] / stock_aligned_export["stock"].iloc[-min(22, len(stock_aligned_export))] - 1) - (stock_aligned_export["bench"].iloc[-1] / stock_aligned_export["bench"].iloc[-min(22, len(stock_aligned_export))] - 1)) * 100 if len(stock_aligned_export) >= 22 else np.nan
                                rel3_export = ((stock_aligned_export["stock"].iloc[-1] / stock_aligned_export["stock"].iloc[-min(64, len(stock_aligned_export))] - 1) - (stock_aligned_export["bench"].iloc[-1] / stock_aligned_export["bench"].iloc[-min(64, len(stock_aligned_export))] - 1)) * 100 if len(stock_aligned_export) >= 64 else np.nan
                                stock_zone_history = pd.Series(
                                    [relative_rotation_zone(stock_aligned_export, pos) for pos in range(len(stock_aligned_export))],
                                    index=stock_aligned_export.index,
                                    dtype="object",
                                )
                                stock_zone_days, stock_zone_entry = _zone_streak_details(stock_zone_history)
                                micro_stock_export_rows.append({
                                    "Micro sector": micro_name, "Group": micro_group, "Stock": symbol.replace(".NS", ""),
                                    "Latest close": last, "1D %": ret1d, "1W %": ret1w, "1M %": ret1,
                                    "3M %": ret3, "6M %": ret6, "1Y %": ret1y,
                                    "1M vs NIFTY 50 (pp)": rel1_export, "3M vs NIFTY 50 (pp)": rel3_export,
                                    "Stock Rotation Zone": (
                                        relative_rotation_zone(stock_aligned_export)
                                        if not stock_aligned_export.empty else "Insufficient data"
                                    ),
                                    "Days in current zone": stock_zone_days,
                                    "Zone entry date": stock_zone_entry,
                                    "Above 50 EMA": bool(last > ema50.iloc[-1]) if pd.notna(ema50.iloc[-1]) else None,
                                    "Daily 200 EMA distance (%)": daily_200_gap,
                                    "Daily 200 EMA signal": daily_200_signal,
                                    "Weekly 200 EMA distance (%)": weekly_200_gap,
                                    "Weekly 200 EMA status": _weekly_200_status(weekly_200_gap),
                                    "Weekly 200 EMA signal": weekly_200_signal,
                                    "MFI 14": stock_confirmation.get("MFI 14", np.nan),
                                    "Volume vs 20D avg": stock_confirmation.get("Volume vs 20D avg", np.nan),
                                })
                                constituent_returns.append((ret1d, ret1w, ret1, ret3, ret6, ret1y))
                                constituent_breadth.append(float(last > float(ema50.iloc[-1])))
                                constituent_series.append(close / float(close.iloc[-min(127, len(close))]) * 100)
                            if not constituent_returns:
                                continue
                            arr = np.array(constituent_returns, dtype=float)
                            avg1d, avg1w, avg1, avg3, avg6, avg1y = np.nanmean(arr, axis=0)
                            breadth = float(np.mean(constituent_breadth)) * 100
                            composite = 0.25 * avg1 + 0.40 * avg3 + 0.25 * avg6 + 0.10 * ((breadth - 50) / 5)
                            avg_mfi = float(np.mean(constituent_mfi)) if constituent_mfi else np.nan
                            avg_volume_ratio = float(np.mean(constituent_volume_ratio)) if constituent_volume_ratio else np.nan
                            mfi_signal = ("Strong inflow" if avg_mfi >= 60 else "Positive" if avg_mfi >= 50 else "Distribution risk" if avg_mfi < 40 else "Neutral") if pd.notna(avg_mfi) else "Unavailable"
                            volume_signal = ("Expansion" if avg_volume_ratio >= 1.5 else "Elevated" if avg_volume_ratio >= 1.2 else "Normal") if pd.notna(avg_volume_ratio) else "Unavailable"
                            avg_weekly_200_gap = float(np.mean(weekly_200_distances)) if weekly_200_distances else np.nan
                            weekly_200_preferred_pct = (sum(3 <= x <= 8 for x in weekly_200_distances) / len(weekly_200_distances) * 100) if weekly_200_distances else np.nan
                            weekly_200_above_pct = (sum(x > 0 for x in weekly_200_distances) / len(weekly_200_distances) * 100) if weekly_200_distances else np.nan
                            weekly_200_status = _weekly_200_status(avg_weekly_200_gap)
                            micro_breadth = _breadth_metrics_from_closes(micro_breadth_closes)
                            micro_rows.append({"Micro sector": micro_name, "Group": micro_group, "Stocks available": len(constituent_returns), "Stocks listed": len(symbols), "1D %": avg1d, "1W %": avg1w, "1M %": avg1, "3M %": avg3, "6M %": avg6, "1Y %": avg1y, "50 EMA breadth %": breadth, "Average MFI 14": avg_mfi, "Average volume vs 20D": avg_volume_ratio, "Flow confirmation": mfi_signal, "Volume confirmation": volume_signal, "Institutional sector flow": "Unavailable · no verified sector-level feed", "Avg. distance from Weekly 200 EMA (%)": avg_weekly_200_gap, "Stocks in preferred 3–8% zone (%)": weekly_200_preferred_pct, "Stocks above Weekly 200 EMA (%)": weekly_200_above_pct, "Weekly 200 EMA status": weekly_200_status, **micro_breadth, "_raw_score": composite})
                            if constituent_series:
                                aligned = pd.concat(constituent_series, axis=1).sort_index()
                                micro_histories[micro_name] = aligned.mean(axis=1)
                    micro_df = pd.DataFrame(micro_rows)
                    if not micro_df.empty:
                        for col in ["1M %", "3M %", "6M %", "_raw_score"]:
                            micro_df[col] = pd.to_numeric(micro_df[col], errors="coerce")
                        for col in ["1M %", "3M %", "6M %", "50 EMA breadth %"]:
                            micro_df[col + " percentile"] = micro_df[col].rank(pct=True) * 100
                        micro_df["Score"] = (micro_df["1M % percentile"] * 0.25 + micro_df["3M % percentile"] * 0.35 + micro_df["6M % percentile"] * 0.25 + micro_df["50 EMA breadth % percentile"] * 0.15).round().astype(int)
                        bench1 = bench.iloc[-1] / bench.iloc[-min(22, len(bench))] * 100 - 100 if len(bench) >= 22 else np.nan
                        bench3 = bench.iloc[-1] / bench.iloc[-min(64, len(bench))] * 100 - 100 if len(bench) >= 64 else np.nan
                        micro_df["1M vs NIFTY 50 (pp)"] = micro_df["1M %"] - bench1
                        micro_df["3M vs NIFTY 50 (pp)"] = micro_df["3M %"] - bench3
                        def _micro_zone(row):
                            ahead = pd.notna(row["3M vs NIFTY 50 (pp)"]) and row["3M vs NIFTY 50 (pp)"] >= 0
                            rising = pd.notna(row["1M vs NIFTY 50 (pp)"]) and row["1M vs NIFTY 50 (pp)"] >= 0
                            return rotation_zone_from_relative_strength(row["1M vs NIFTY 50 (pp)"], row["3M vs NIFTY 50 (pp)"])
                        micro_df["Zone"] = micro_df.apply(_micro_zone, axis=1)
                        # Canonical 1W relative strength: same equal-weight microsector basket
                        # and NIFTY 50 benchmark used by this Main Dashboard rotation table.
                        bench1w = (bench.iloc[-1] / bench.iloc[-6] - 1) * 100 if len(bench) >= 6 and bench.iloc[-6] else np.nan
                        micro_df["1W vs NIFTY 50 (pp)"] = micro_df["1W %"] - bench1w
                        # Share the exact Main Dashboard microsector zones and strength with every tab.
                        st.session_state["master_microsector_rotation_zones"] = dict(zip(
                            micro_df["Micro sector"].astype(str), micro_df["Zone"].astype(str)
                        ))
                        st.session_state["master_microsector_rotation_weekly_strength"] = {
                            str(item["Micro sector"]): (
                                float(item["1W vs NIFTY 50 (pp)"])
                                if pd.notna(item.get("1W vs NIFTY 50 (pp)")) else np.nan
                            )
                            for _, item in micro_df.iterrows()
                        }
                        st.session_state["master_microsector_rotation_asof"] = str(
                            pd.to_datetime(micro_df.get("Data date", pd.Series(dtype=object)), errors="coerce").max()
                        ) if "Data date" in micro_df.columns else st.session_state.get("ivi_sector_rotation_asof", "")
                        # Sector and microsector maps remain separate authoritative datasets.
                        # Never overwrite sector-index zones with a microsector-derived group estimate.
                        micro_zone_durations = {}
                        for micro_name, history in micro_histories.items():
                            aligned_micro = pd.concat([history.rename("micro"), bench.rename("bench")], axis=1).dropna()
                            if len(aligned_micro) >= 64:
                                rel1_hist = (aligned_micro["micro"] / aligned_micro["micro"].shift(21) - 1) - (aligned_micro["bench"] / aligned_micro["bench"].shift(21) - 1)
                                rel3_hist = (aligned_micro["micro"] / aligned_micro["micro"].shift(63) - 1) - (aligned_micro["bench"] / aligned_micro["bench"].shift(63) - 1)
                                hist_zones = pd.Series(
                                    np.select(
                                        [(rel3_hist >= 0) & (rel1_hist >= 0), (rel3_hist >= 0) & (rel1_hist < 0), (rel3_hist < 0) & (rel1_hist >= 0)],
                                        ["Leading", "Weakening", "Improving"], default="Lagging"
                                    ),
                                    index=aligned_micro.index,
                                ).where(rel1_hist.notna() & rel3_hist.notna())
                                micro_zone_durations[micro_name] = _zone_streak_details(hist_zones)
                            else:
                                micro_zone_durations[micro_name] = (0, None)
                        micro_df["Days in current zone"] = micro_df["Micro sector"].map(lambda name: micro_zone_durations.get(name, (0, None))[0])
                        micro_df["Zone entry date"] = micro_df["Micro sector"].map(lambda name: micro_zone_durations.get(name, (0, None))[1])

                        # Sector/microsector matrix generated directly from the canonical F&O master.
                        if st.session_state.get("public_data_rotation_status"):
                            st.caption("Public data: " + " · ".join(st.session_state["public_data_rotation_status"]))

                        st.markdown("### Sector & Microsector Rotation Matrix")
                        st.caption("The matrix uses the exact 11-sector / 54-microsector taxonomy supplied in the F&O master. Both sector and microsector zones use the dashboard's shared rotation calculations.")
                        try:
                            _matrix_sector_lookup = {
                                str(row.get("Sector")): row for row in official_rows if row.get("Sector")
                            }
                            _matrix_micro_lookup = {
                                str(row.get("Micro sector")): row for row in micro_df.to_dict("records")
                            } if isinstance(micro_df, pd.DataFrame) and not micro_df.empty else {}
                            _matrix_rows = []
                            _source_groups = CANONICAL_MICROSECTOR_MASTER[["Sector", "Microsector"]].drop_duplicates().sort_values(["Sector", "Microsector"])
                            for _mapping in _source_groups.to_dict("records"):
                                _parent, _micro = str(_mapping["Sector"]), str(_mapping["Microsector"])
                                _sector_row = _matrix_sector_lookup.get(_parent, {})
                                _micro_row = _matrix_micro_lookup.get(_micro, {})
                                _matrix_rows.append({
                                    "Sector": _parent,
                                    "Sector Zone": st.session_state.get("master_sector_rotation_zones", {}).get(_parent, "Insufficient data"),
                                    "Entered Zone": _sector_row.get("Official zone entry date") or "Insufficient history",
                                    "Linked Microsector": _micro,
                                    "Microsector Zone": _micro_row.get("Zone") or st.session_state.get("master_microsector_rotation_zones", {}).get(_micro, "Insufficient data"),
                                    "Entered Zone ": _micro_row.get("Zone entry date") or "Insufficient history",
                                })
                            _matrix_df = pd.DataFrame(_matrix_rows)
                            _matrix_sector_filter = st.selectbox(
                                "Filter parent sector", ["All sectors"] + sorted(_matrix_df["Sector"].unique().tolist()),
                                key="canonical_matrix_sector_filter"
                            )
                            _matrix_zone_filter = st.selectbox(
                                "Filter by zone", ["All zones", "Leading", "Improving", "Weakening", "Lagging"],
                                key="canonical_matrix_zone_filter"
                            )
                            _matrix_view = _matrix_df.copy()
                            if _matrix_sector_filter != "All sectors":
                                _matrix_view = _matrix_view[_matrix_view["Sector"] == _matrix_sector_filter]
                            if _matrix_zone_filter != "All zones":
                                _matrix_view = _matrix_view[
                                    (_matrix_view["Sector Zone"] == _matrix_zone_filter)
                                    | (_matrix_view["Microsector Zone"] == _matrix_zone_filter)
                                ]
                            st.caption(f"{len(_matrix_view)} of 54 canonical microsectors shown. Cell colours indicate the current rotation zone.")
                            _matrix_display = _matrix_view[["Sector", "Entered Zone", "Linked Microsector", "Entered Zone "]].copy()
                            _matrix_display.columns = ["Sector", "Sector Entered Zone", "Linked Microsector", "Microsector Entered Zone"]
                            _matrix_styles = pd.DataFrame("", index=_matrix_display.index, columns=_matrix_display.columns)
                            for _row_index, _row in _matrix_view.iterrows():
                                _matrix_styles.at[_row_index, "Sector"] = _rotation_zone_cell_css(_row["Sector Zone"])
                                _matrix_styles.at[_row_index, "Linked Microsector"] = _rotation_zone_cell_css(_row["Microsector Zone"])
                            _matrix_styled = _matrix_display.style.apply(lambda _: _matrix_styles, axis=None)
                            st.dataframe(_matrix_styled, use_container_width=True, hide_index=True)
                            st.download_button(
                                "⬇ Download Sector & Microsector Rotation Matrix CSV",
                                _matrix_display.to_csv(index=False).encode("utf-8-sig"),
                                file_name="canonical_sector_microsector_rotation_matrix.csv",
                                mime="text/csv", key="download_canonical_sector_microsector_matrix"
                            )
                        except Exception as _matrix_error:
                            st.warning(f"Sector & Microsector Rotation Matrix could not be built: {type(_matrix_error).__name__}. Check the canonical F&O master and rotation data.")

                        # Focused watchlist: NSE 500 Stage 2 stocks in B1/B2 bases,
                        # belonging to micro-sectors currently classified as Leading.
                        st.subheader("Leading Microsector · Stage 2 B1/B2 Watchlist")
                        st.caption("Uses the existing NSE 500 screener's completed-week Stage and base classifications. Only stocks mapped to a currently Leading microsector are shown. No additional EMA, volume or breakout filter is applied.")
                        nse_stage_results = st.session_state.get("nse500_rs_stage_results", pd.DataFrame())
                        leading_micro_names = set(
                            micro_df.loc[micro_df["Zone"] == "Leading", "Micro sector"].astype(str)
                        )
                        micro_membership = pd.DataFrame(micro_stock_export_rows)
                        if (
                            not nse_stage_results.empty
                            and {"Symbol", "Stage", "Base Setup"}.issubset(nse_stage_results.columns)
                            and not micro_membership.empty
                        ):
                            micro_membership = micro_membership[
                                micro_membership["Micro sector"].astype(str).isin(leading_micro_names)
                            ][["Micro sector", "Group", "Stock", "Stock Rotation Zone", "Days in current zone", "Zone entry date", "1M vs NIFTY 50 (pp)", "3M vs NIFTY 50 (pp)"]].drop_duplicates()
                            leading_stage2_bases = nse_stage_results[
                                (nse_stage_results["Stage"] == "Stage 2 · Uptrend")
                                & (nse_stage_results["Base Setup"].isin([
                                    "B1 · First base phase", "B2 · Second base phase"
                                ]))
                            ].copy()
                            if not leading_stage2_bases.empty and not micro_membership.empty:
                                leading_stage2_bases = leading_stage2_bases.merge(
                                    micro_membership,
                                    left_on="Symbol",
                                    right_on="Stock",
                                    how="inner",
                                )
                                # Put the fastest decision-making fields first for narrow screens.
                                watch_cols = [
                                    "Micro sector", "Symbol", "Zone entry date", "Days in current zone", "Base Setup", "Stock Rotation Zone",
                                    "RS Rank", "Price", "1M vs NIFTY 50 (pp)", "3M vs NIFTY 50 (pp)",
                                    "Company", "Group", "Stage", "Gap vs 30W %",
                                    "30W Slope %", "4W Return %", "12W Return %",
                                ]
                                watch_cols = [column for column in watch_cols if column in leading_stage2_bases.columns]
                                zone_order = {"Leading": 0, "Improving": 1, "Weakening": 2, "Lagging": 3, "Insufficient data": 4}
                                leading_stage2_bases["_zone_order"] = leading_stage2_bases["Stock Rotation Zone"].map(zone_order).fillna(4)
                                leading_stage2_bases = leading_stage2_bases.sort_values(
                                    ["Micro sector", "_zone_order", "RS Rank"],
                                    ascending=[True, True, False],
                                    na_position="last",
                                ).drop(columns=["_zone_order"])
                                st.caption(
                                    f"{len(leading_stage2_bases)} stock–microsector matches across "
                                    f"{leading_stage2_bases['Micro sector'].nunique()} leading microsectors."
                                )
                                st.caption("Stock Rotation Zone is colour-coded: green = Leading, blue = Improving, amber = Weakening, red = Lagging. Stocks remain listed regardless of their individual zone.")
                                st.dataframe(
                                    _style_rotation_table(
                                        leading_stage2_bases[watch_cols].reset_index(drop=True),
                                        zone_columns=("Stock Rotation Zone",),
                                    ),
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(480, 45 + 36 * len(leading_stage2_bases)),
                                )
                                st.download_button(
                                    "⬇ Download Leading Microsector Stage 2 B1/B2 Watchlist",
                                    leading_stage2_bases[watch_cols].to_csv(index=False).encode("utf-8-sig"),
                                    file_name="leading_microsector_stage2_b1_b2.csv",
                                    mime="text/csv",
                                    key="download_leading_microsector_stage2_b1_b2",
                                )
                            else:
                                st.info("No NSE 500 Stage 2 B1/B2 stocks currently belong to a Leading microsector.")
                        else:
                            st.info("The NSE 500 screener results or microsector constituent data are not available yet. Refresh the relevant data and this watchlist will populate automatically.")

                        # Dual-confirmation stock-strength scan: qualifying micro-sectors are retained.
                        # Validate the broad sector only where a reliable mapping and current zone exist.
                        # Unmapped groups remain included and are labelled transparently.
                        # Canonical basket parent names are already the approved Sector labels.
                        # Do not translate them through the retired legacy broad-group crosswalk.
                        micro_group_to_main_sector = {
                            str(parent_sector): str(parent_sector)
                            for parent_sector, _symbols in MICRO_SECTORS.values()
                        }
                        current_main_zones = st.session_state.get("master_sector_rotation_zones", {})
                        eligible_main_sectors = {
                            sector for sector, zone in current_main_zones.items()
                            if zone in ["Leading", "Improving"]
                        }
                        eligible_micro_sectors = set(micro_df.loc[micro_df["Zone"].isin(["Leading", "Improving"]), "Micro sector"])
                        strength_scan = pd.DataFrame(micro_stock_export_rows)
                        if not strength_scan.empty and eligible_micro_sectors:
                            strength_scan = strength_scan[strength_scan["Micro sector"].isin(eligible_micro_sectors)].copy()
                            strength_scan["Main sector"] = strength_scan["Group"].map(micro_group_to_main_sector)
                            # Where a broad-sector mapping exists, require its zone to be Leading/Improving.
                            # Where no reliable mapping exists, retain the stock on its qualifying micro-sector
                            # zone and label the broad-sector check as unavailable instead of excluding it.
                            strength_scan["Main sector zone"] = strength_scan["Main sector"].map(current_main_zones)
                            # Apply a parent-sector zone filter only where an exact same-name
                            # sector-index signal exists. Other canonical sectors remain eligible
                            # on their own microsector zone; no guessed crosswalk is introduced.
                            has_exact_sector_index = strength_scan["Main sector"].isin(current_main_zones)
                            strength_scan = strength_scan[
                                (~has_exact_sector_index) | strength_scan["Main sector zone"].isin(["Leading", "Improving"])
                            ].copy()
                            strength_scan["Main sector"] = strength_scan["Main sector"].fillna("Unmapped")
                            strength_scan["Main sector zone"] = strength_scan["Main sector zone"].fillna(
                                "Not separately indexed · microsector zone governs"
                            )
                            strength_scan["Micro sector zone"] = strength_scan["Micro sector"].map(
                                micro_df.set_index("Micro sector")["Zone"].to_dict()
                            )
                            strength_scan["Daily 200 EMA distance (%)"] = pd.to_numeric(strength_scan["Daily 200 EMA distance (%)"], errors="coerce")
                            strength_scan["Weekly 200 EMA distance (%)"] = pd.to_numeric(strength_scan["Weekly 200 EMA distance (%)"], errors="coerce")
                            daily_qualifies = strength_scan["Daily 200 EMA signal"].isin(["Fresh cross above", "Above 200 EMA · 0–3%"])
                            weekly_qualifies = strength_scan["Weekly 200 EMA signal"].isin(["Fresh cross above", "Above 200 EMA · 0–3%"])
                            strength_scan = strength_scan[daily_qualifies | weekly_qualifies].copy()
                            strength_scan["EMA setup"] = strength_scan.apply(
                                lambda row: "Daily + Weekly" if row["Daily 200 EMA signal"] in ["Fresh cross above", "Above 200 EMA · 0–3%"] and row["Weekly 200 EMA signal"] in ["Fresh cross above", "Above 200 EMA · 0–3%"]
                                else "Daily only" if row["Daily 200 EMA signal"] in ["Fresh cross above", "Above 200 EMA · 0–3%"] else "Weekly only", axis=1
                            )
                            strength_scan["Fresh crossover"] = strength_scan.apply(
                                lambda row: "Yes" if row["Daily 200 EMA signal"] == "Fresh cross above" or row["Weekly 200 EMA signal"] == "Fresh cross above" else "No", axis=1
                            )
                            # One row per stock; retain all qualifying micro-sector memberships.
                            if not strength_scan.empty:
                                strength_scan = strength_scan.sort_values(
                                    ["Fresh crossover", "EMA setup", "Daily 200 EMA distance (%)", "Weekly 200 EMA distance (%)"],
                                    ascending=[False, True, True, True], na_position="last"
                                )
                                aggregations = {
                                    "Micro sector": lambda values: ", ".join(sorted(set(map(str, values)))),
                                    "Group": "first", "Main sector": "first",
                                    "Main sector zone": "first", "Micro sector zone": lambda values: ", ".join(sorted(set(map(str, values)))),
                                }
                                for column in strength_scan.columns:
                                    if column not in ["Stock"] and column not in aggregations:
                                        aggregations[column] = "first"
                                strength_scan = strength_scan.groupby("Stock", as_index=False).agg(aggregations)
                        st.subheader("Stock strength scanner · Broad + Micro sectors")
                        st.caption('A stock is eligible when its micro sector is Leading or Improving and, where a reliable broad-sector mapping exists, its broad sector is also Leading or Improving. Unmapped groups are retained and labelled "Not mapped · micro-sector only" rather than excluded. Within the eligible universe, either Daily or Weekly 200 EMA must show a fresh upward crossover or price 0–3% above the EMA. One row per stock; all qualifying micro-sector memberships are retained.')
                        if not strength_scan.empty:
                            strength_cols = ["Main sector", "Main sector zone", "Micro sector", "Micro sector zone", "Group", "Stock", "Latest close", "EMA setup", "Fresh crossover", "Daily 200 EMA distance (%)", "Daily 200 EMA signal", "Weekly 200 EMA distance (%)", "Weekly 200 EMA signal", "1D %", "1W %", "1M %", "3M %", "MFI 14", "Volume vs 20D avg"]
                            strength_display = strength_scan[strength_cols].reset_index(drop=True)
                            st.dataframe(_style_rotation_table(strength_display, zone_columns=("Main sector zone", "Micro sector zone"), transition_columns=("Daily 200 EMA signal", "Weekly 200 EMA signal")), use_container_width=True, hide_index=True)
                            st.download_button("⬇ Download stock strength scanner CSV", strength_display.to_csv(index=False).encode("utf-8-sig"), file_name="leading_improving_200ema_strength.csv", mime="text/csv", key="download_leading_improving_200ema_strength")
                        else:
                            st.info("No stocks currently meet the sector-eligibility and Daily/Weekly 200 EMA rules. Unmapped micro groups are retained when their micro-sector zone qualifies.")
                        # Micro-sector institutional context is inherited only from an explicitly
                        # mapped NSDL parent industry. It is labelled as parent context, never as
                        # a direct micro-sector transaction figure.
                        micro_fpi_group_crosswalk = {
                            "Pharma": ["Healthcare"], "Healthcare": ["Healthcare"],
                            "Technology": ["Information Technology"],
                            "Telecom": ["Telecommunication"],
                            "Financials": ["Financial Services"],
                            "Chemicals": ["Chemicals"],
                            "Consumer Durables": ["Consumer Durables"],
                            "Consumer": ["Consumer Durables", "Consumer Services", "Fast Moving Consumer Goods"],
                            "Auto": ["Automobile and Auto Components"],
                            "Power": ["Power"],
                            "Textiles": ["Textiles"],
                            "Construction": ["Construction", "Construction Materials"],
                            "Real Estate": ["Realty"],
                            "Energy": ["Oil, Gas & Consumable Fuels"],
                            "Utilities": ["Utilities"],
                            "Services": ["Services"],
                            "Media & Services": ["Media, Entertainment & Publication"],
                        }
                        micro_fpi_values = {}
                        if "fpi_frame" in locals() and isinstance(fpi_frame, pd.DataFrame) and not fpi_frame.empty:
                            micro_fpi_values = dict(zip(fpi_frame["NSDL sector"].astype(str), pd.to_numeric(fpi_frame["FPI net equity investment (₹ crore)"], errors="coerce")))
                        micro_df["FPI parent industry context (₹ Cr)"] = micro_df["Group"].apply(
                            lambda group: sum(float(micro_fpi_values[name]) for name in micro_fpi_group_crosswalk.get(str(group), [])
                                              if name in micro_fpi_values and pd.notna(micro_fpi_values[name]))
                            if any(name in micro_fpi_values and pd.notna(micro_fpi_values[name]) for name in micro_fpi_group_crosswalk.get(str(group), []))
                            else np.nan
                        )
                        micro_df["FPI context mapping"] = micro_df["Group"].apply(
                            lambda group: "Parent-industry context · not micro-sector flow"
                            if any(name in micro_fpi_values and pd.notna(micro_fpi_values[name]) for name in micro_fpi_group_crosswalk.get(str(group), []))
                            else "No direct NSDL parent mapping"
                        )
                        micro_df = micro_df.sort_values("Score", ascending=False).reset_index(drop=True)
                        micro_export = micro_df.drop(columns=["_raw_score"], errors="ignore").copy()
                        micro_stock_export = pd.DataFrame(micro_stock_export_rows)

                        # Publish public read-only snapshots to a dedicated branch.
                        # This never writes to the application-code branch or exposes credentials.
                        try:
                            from public_data_publisher import publish_dataset
                            _public_meta = {
                                "universe": "Canonical F&O master",
                                "stocks": int(len(CANONICAL_MICROSECTOR_MASTER)),
                                "sectors": int(CANONICAL_MICROSECTOR_MASTER["Sector"].nunique()),
                                "microsectors": int(CANONICAL_MICROSECTOR_MASTER["Microsector"].nunique()),
                                "rotation_method": "Existing dashboard relative-strength calculation",
                            }
                            _public_sector_frame = locals().get("sector_export")
                            if not isinstance(_public_sector_frame, pd.DataFrame):
                                _public_sector_frame = pd.DataFrame(locals().get("official_rows", []))
                            _public_results = [
                                publish_dataset("sector-rotation", _public_sector_frame,
                                                {**_public_meta, "dataset_scope": "11 canonical parent sectors"}),
                                publish_dataset("microsector-rotation", micro_export,
                                                {**_public_meta, "dataset_scope": "54 canonical microsectors"}),
                                publish_dataset("stock-rotation", micro_stock_export,
                                                {**_public_meta, "dataset_scope": "221 canonical F&O constituents"}),
                            ]
                            st.session_state["public_data_rotation_status"] = [message for ok, message in _public_results]
                        except Exception as _public_publish_error:
                            st.session_state["public_data_rotation_status"] = [
                                f"Public snapshot publishing unavailable ({type(_public_publish_error).__name__})."
                            ]

                        # Daily resilience board: separate from the existing weekly rotation score and zones.
                        st.markdown("---")
                        st.markdown("## Daily Sector Strength & Resilience")
                        st.caption("Ranks the latest completed daily session. Relative strength = sector return minus NIFTY 50 return, in percentage points (pp). This is a daily price-performance view, not a prediction or institutional-flow measure.")
                        resilience_nifty = market_data.get("NIFTY 50", pd.DataFrame()).copy()
                        resilience_nifty_return = np.nan
                        resilience_date = None
                        if not resilience_nifty.empty and {"Date", "Close"}.issubset(resilience_nifty.columns):
                            resilience_nifty = resilience_nifty.dropna(subset=["Date", "Close"]).copy()
                            resilience_nifty["_session"] = pd.to_datetime(resilience_nifty["Date"], errors="coerce").dt.date
                            resilience_nifty = resilience_nifty.dropna(subset=["_session"]).sort_values("_session").drop_duplicates("_session", keep="last")
                            if len(resilience_nifty) >= 2:
                                resilience_nifty_return = (float(resilience_nifty["Close"].iloc[-1]) / float(resilience_nifty["Close"].iloc[-2]) - 1) * 100
                                resilience_date = pd.to_datetime(resilience_nifty["_session"].iloc[-1]).strftime("%d %b %Y")
                        resilience_rows = []
                        for item in sector_rows:
                            ticker = item.get("Ticker")
                            if not ticker:
                                continue
                            # Reuse the same daily history already used by sector rotation where possible.
                            daily_frame, _daily_error = get_history(ticker, "1mo", "1d")
                            if daily_frame.empty or not {"Date", "Close"}.issubset(daily_frame.columns):
                                continue
                            daily_frame = daily_frame.dropna(subset=["Date", "Close"]).copy()
                            daily_frame["_session"] = pd.to_datetime(daily_frame["Date"], errors="coerce").dt.date
                            daily_frame = daily_frame.dropna(subset=["_session"]).sort_values("_session").drop_duplicates("_session", keep="last")
                            aligned_daily = pd.merge(
                                daily_frame[["_session", "Close"]].rename(columns={"Close": "Sector close"}),
                                resilience_nifty[["_session", "Close"]].rename(columns={"Close": "NIFTY close"}),
                                on="_session", how="inner"
                            ) if not resilience_nifty.empty else pd.DataFrame()
                            if len(aligned_daily) < 2:
                                continue
                            sector_day_return = (float(aligned_daily["Sector close"].iloc[-1]) / float(aligned_daily["Sector close"].iloc[-2]) - 1) * 100
                            nifty_day_return = (float(aligned_daily["NIFTY close"].iloc[-1]) / float(aligned_daily["NIFTY close"].iloc[-2]) - 1) * 100
                            resilience_rows.append({
                                "Sector": item["Sector"], "Daily return %": sector_day_return,
                                "NIFTY return %": nifty_day_return,
                                "Relative strength vs NIFTY (pp)": sector_day_return - nifty_day_return,
                                "Weekly rotation zone": item.get("Current zone", "Unavailable"),
                                "Data date": pd.to_datetime(aligned_daily["_session"].iloc[-1]).strftime("%d %b %Y"),
                            })
                        resilience_df = pd.DataFrame(resilience_rows)
                        crash_day = pd.notna(resilience_nifty_return) and resilience_nifty_return <= -1.0
                        if pd.notna(resilience_nifty_return):
                            crash_label = "CRASH-DAY MODE" if crash_day else "Normal session"
                            crash_color = "#ef4444" if crash_day else "#22c55e"
                            st.markdown(
                                f'<div style="border:1px solid {crash_color};border-left:5px solid {crash_color};border-radius:10px;padding:10px 13px;margin:6px 0 10px;">'
                                f'<b style="color:{crash_color};">{crash_label}</b> · NIFTY 50 {resilience_nifty_return:+.2f}%'
                                + (f' · Latest session: {html.escape(str(resilience_date))}' if resilience_date else '')
                                + (' · Crash threshold: NIFTY daily return ≤ −1.00%' if crash_day else ' · Crash highlight activates at NIFTY daily return ≤ −1.00%')
                                + '</div>', unsafe_allow_html=True
                            )
                        else:
                            st.warning("NIFTY daily return unavailable. Crash-day status and relative-strength ranking cannot be confirmed.")
                        if not resilience_df.empty:
                            resilience_df["Session classification"] = np.where(
                                resilience_df["Daily return %"] > 0, "Positive",
                                np.where(resilience_df["Relative strength vs NIFTY (pp)"] > 0, "Fell less than NIFTY", "Underperformed")
                            )
                            resilience_df = resilience_df.sort_values(
                                ["Relative strength vs NIFTY (pp)", "Daily return %"],
                                ascending=[False, False], na_position="last"
                            ).reset_index(drop=True)
                            resilience_df.insert(0, "Rank", np.arange(1, len(resilience_df) + 1))
                            if crash_day:
                                st.success("Crash-day leaders are ranked first by resilience versus NIFTY. A positive relative-strength value means the sector fell less than NIFTY; it does not necessarily mean the sector gained.")
                            st.markdown("**Daily sector ranking · strongest relative performance first**")
                            st.dataframe(_style_rotation_table(resilience_df, zone_columns=("Weekly rotation zone",)), use_container_width=True, hide_index=True)
                            resilience_top = resilience_df.head(5)
                            st.markdown("**Top resilient sectors**")
                            st.dataframe(resilience_top[["Sector", "Daily return %", "Relative strength vs NIFTY (pp)", "Session classification", "Weekly rotation zone"]], use_container_width=True, hide_index=True)
                            st.download_button(
                                "⬇ Download daily sector resilience CSV",
                                resilience_df.to_csv(index=False).encode("utf-8-sig"),
                                file_name="daily_sector_strength_resilience.csv", mime="text/csv",
                                key="download_daily_sector_resilience"
                            )
                        else:
                            st.info("Daily sector index data is unavailable for this session. No sector rankings have been fabricated.")

                        # Weekly official-index resilience board: same official indices and NIFTY 50 benchmark.
                        st.markdown("---")
                        st.markdown("## Weekly Sector Strength & Resilience")
                        st.caption("Ranks the latest completed trading week using equal-weight F&O sector baskets versus NIFTY 50. Weekly relative strength = sector weekly return minus NIFTY 50 weekly return, in percentage points (pp). The Official sector zone is a separate 1M/3M classification, not a weekly zone. This is independent of the daily board and canonical microsector model.")
                        weekly_resilience_rows = []
                        weekly_benchmark = resilience_nifty.copy()
                        if not weekly_benchmark.empty and {"_session", "Close"}.issubset(weekly_benchmark.columns):
                            weekly_benchmark["_session"] = pd.to_datetime(weekly_benchmark["_session"], errors="coerce")
                            weekly_benchmark = weekly_benchmark.dropna(subset=["_session", "Close"]).sort_values("_session")
                        else:
                            weekly_benchmark = pd.DataFrame()
                        if not weekly_benchmark.empty:
                            weekly_today = datetime.now(ZoneInfo("Asia/Kolkata"))
                            current_week_friday = pd.Timestamp(weekly_today.date()) + pd.Timedelta(days=(4 - weekly_today.weekday()) % 7)
                            _weekly_nifty = weekly_benchmark.set_index("_session")["Close"].copy()
                            for _sector_name, _sector_symbols in sorted(SECTOR_STOCKS.items()):
                                _member_weekly_returns = []
                                for _ticker in _sector_symbols:
                                    try:
                                        _close = pd.to_numeric(_canonical_sector_close(_ticker), errors="coerce").dropna().sort_index()
                                        _close.index = pd.to_datetime(_close.index, errors="coerce").date
                                        _aligned = pd.concat([_close.rename("Stock close"), _weekly_nifty.rename("NIFTY close")], axis=1).dropna().sort_index()
                                        if len(_aligned) < 10:
                                            continue
                                        _weekly = _aligned.resample("W-FRI").last().dropna()
                                        if (weekly_today.weekday() < 4 or (weekly_today.weekday() == 4 and weekly_today.hour * 60 + weekly_today.minute < 15 * 60 + 30)):
                                            if not _weekly.empty and _weekly.index[-1].date() == current_week_friday.date():
                                                _weekly = _weekly.iloc[:-1]
                                        if len(_weekly) < 2:
                                            continue
                                        _member_weekly_returns.append((float(_weekly["Stock close"].iloc[-1]) / float(_weekly["Stock close"].iloc[-2]) - 1) * 100)
                                        _nifty_week_return = (float(_weekly["NIFTY close"].iloc[-1]) / float(_weekly["NIFTY close"].iloc[-2]) - 1) * 100
                                        _week_ending = _weekly.index[-1].strftime("%d %b %Y")
                                    except Exception:
                                        continue
                                if not _member_weekly_returns:
                                    continue
                                _sector_week_return = float(np.mean(_member_weekly_returns))
                                weekly_resilience_rows.append({
                                    "Sector": _sector_name,
                                    "Official index": "Equal-weight F&O basket",
                                    "Stocks measured": len(_member_weekly_returns),
                                    "Weekly return %": _sector_week_return,
                                    "NIFTY 50 weekly return %": _nifty_week_return,
                                    "Relative strength vs NIFTY 50 (pp)": _sector_week_return - _nifty_week_return,
                                    "Official sector zone (1M/3M)": st.session_state.get("master_sector_rotation_zones", {}).get(_sector_name, "Insufficient data"),
                                    "Week ending": _week_ending,
                                })
                        weekly_resilience_df = pd.DataFrame(weekly_resilience_rows)
                        if not weekly_resilience_df.empty:
                            weekly_resilience_df = weekly_resilience_df.sort_values(
                                ["Relative strength vs NIFTY 50 (pp)", "Weekly return %"],
                                ascending=[False, False], na_position="last"
                            ).reset_index(drop=True)
                            weekly_resilience_df.insert(0, "Rank", np.arange(1, len(weekly_resilience_df) + 1))
                            st.markdown("**Weekly sector ranking · strongest relative performance first**")
                            st.dataframe(_style_rotation_table(weekly_resilience_df, zone_columns=("Official sector zone (1M/3M)",)), use_container_width=True, hide_index=True)
                            st.download_button(
                                "⬇ Download weekly sector resilience CSV",
                                weekly_resilience_df.to_csv(index=False).encode("utf-8-sig"),
                                file_name="weekly_sector_strength_resilience.csv", mime="text/csv",
                                key="download_weekly_sector_resilience"
                            )
                        else:
                            st.info("Completed weekly F&O sector-basket history is unavailable. No weekly sector rankings have been fabricated.")

                        # Microsector daily confirmation uses the existing constituent-weighted daily returns.
                        if isinstance(micro_df, pd.DataFrame) and not micro_df.empty and "1D %" in micro_df.columns:
                            micro_daily = micro_df[["Micro sector", "Group", "1D %", "Zone", "Stocks available", "Stocks listed"]].copy()
                            micro_daily["1D %"] = pd.to_numeric(micro_daily["1D %"], errors="coerce")
                            micro_daily = micro_daily.dropna(subset=["1D %"]).sort_values("1D %", ascending=False)
                            st.markdown("**Microsector confirmation · constituent-weighted daily performance**")
                            st.caption("Microsector returns are equal-weight averages of available mapped constituent returns in the existing microsector pipeline. They are not official microsector index returns.")
                            st.dataframe(_style_rotation_table(micro_daily, zone_columns=("Zone",)), use_container_width=True, hide_index=True)
                        else:
                            st.info("Microsector daily confirmation is unavailable because constituent daily returns are incomplete.")

                        # Stock drilldown uses the already-fetched conventional-sector constituent prices.
                        if not resilience_df.empty and "sector_breadth_raw" in locals():
                            resilient_sector_names = resilience_df["Sector"].tolist()
                            stock_sector_choice = st.selectbox(
                                "Show performing stocks within sector",
                                resilient_sector_names,
                                index=0,
                                key="daily_resilience_stock_sector"
                            )
                            stock_rows = []
                            stage_results_for_resilience = st.session_state.get("nse500_rs_stage_results", pd.DataFrame())
                            stage2_lookup = {}
                            if isinstance(stage_results_for_resilience, pd.DataFrame) and {"Symbol", "Stage", "Base Setup"}.issubset(stage_results_for_resilience.columns):
                                stage2_frame = stage_results_for_resilience[
                                    (stage_results_for_resilience["Stage"] == "Stage 2 · Uptrend")
                                    & (stage_results_for_resilience["Base Setup"].isin(["B1 · First base phase", "B2 · Second base phase"]))
                                ]
                                stage2_lookup = dict(zip(stage2_frame["Symbol"].astype(str).str.replace(".NS", "", regex=False), stage2_frame["Base Setup"].astype(str)))
                            # Build a one-to-many stock → microsector membership map.
                            # A stock can legitimately belong to more than one microsector;
                            # never collapse memberships with dict(zip(stock, zone)).
                            stock_microsector_memberships = {}
                            for micro_name, (_micro_group, micro_symbols) in MICRO_SECTORS.items():
                                for micro_symbol in micro_symbols:
                                    stock_key = str(micro_symbol).replace(".NS", "")
                                    stock_microsector_memberships.setdefault(stock_key, [])
                                    if micro_name not in stock_microsector_memberships[stock_key]:
                                        stock_microsector_memberships[stock_key].append(micro_name)

                            stock_microsector_zone_lookup = {}
                            if isinstance(micro_stock_export, pd.DataFrame) and not micro_stock_export.empty and {"Stock", "Micro sector", "Stock Rotation Zone"}.issubset(micro_stock_export.columns):
                                for _membership in micro_stock_export[["Stock", "Micro sector", "Stock Rotation Zone"]].dropna(subset=["Stock", "Micro sector"]).to_dict("records"):
                                    _stock_key = str(_membership["Stock"]).replace(".NS", "")
                                    _micro_key = str(_membership["Micro sector"])
                                    _zone_value = str(_membership["Stock Rotation Zone"])
                                    if _zone_value in {"Leading", "Improving", "Weakening", "Lagging"}:
                                        stock_microsector_zone_lookup[(_stock_key, _micro_key)] = _zone_value

                            def _stock_microsector_display(stock_key):
                                memberships = stock_microsector_memberships.get(str(stock_key), [])
                                if not memberships:
                                    return "Not mapped"
                                labels = []
                                for micro_name in sorted(memberships):
                                    zone = stock_microsector_zone_lookup.get((str(stock_key), micro_name))
                                    labels.append(f"{micro_name} ({zone})" if zone else f"{micro_name} (zone unavailable)")
                                return "; ".join(labels)
                            resilience_previous_session = resilience_nifty["_session"].iloc[-2] if len(resilience_nifty) >= 2 else None
                            resilience_target_session = resilience_nifty["_session"].iloc[-1] if len(resilience_nifty) >= 2 else None
                            if resilience_previous_session is not None and resilience_target_session is not None:
                                st.caption(
                                    "Stock returns use the same two completed sessions as NIFTY: "
                                    f"{pd.to_datetime(resilience_previous_session).strftime('%d %b %Y')} → "
                                    f"{pd.to_datetime(resilience_target_session).strftime('%d %b %Y')}. "
                                    "Stocks without both exact daily closes are excluded."
                                )
                            for symbol in SECTOR_STOCKS.get(stock_sector_choice, []):
                                close_series = _sector_breadth_close(symbol)
                                close_series = pd.to_numeric(close_series, errors="coerce").dropna().sort_index()
                                # The large multi-symbol Yahoo download can omit symbols; fall back to
                                # the app's validated single-symbol history route for the selected basket.
                                if len(close_series) < 2:
                                    fallback_frame, _fallback_error = get_history(symbol, "1mo", "1d")
                                    if not fallback_frame.empty and {"Date", "Close"}.issubset(fallback_frame.columns):
                                        fallback_frame = fallback_frame.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last")
                                        close_series = pd.Series(
                                            pd.to_numeric(fallback_frame["Close"], errors="coerce").values,
                                            index=pd.to_datetime(fallback_frame["Date"], errors="coerce")
                                        ).dropna()
                                if close_series.empty or resilience_target_session is None or resilience_previous_session is None:
                                    continue

                                # Align every constituent to the exact NIFTY comparison sessions.
                                # Never compare a stale constituent candle with a newer index candle.
                                stock_daily = pd.DataFrame({
                                    "Date": pd.to_datetime(close_series.index, errors="coerce"),
                                    "Close": pd.to_numeric(close_series.values, errors="coerce"),
                                }).dropna(subset=["Date", "Close"])
                                if stock_daily.empty:
                                    continue
                                if stock_daily["Date"].dt.tz is not None:
                                    stock_daily["Date"] = stock_daily["Date"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
                                stock_daily["_session"] = stock_daily["Date"].dt.date
                                stock_daily = stock_daily.sort_values("Date").drop_duplicates("_session", keep="last")
                                stock_prices = stock_daily.set_index("_session")["Close"]
                                if resilience_previous_session not in stock_prices.index or resilience_target_session not in stock_prices.index:
                                    continue
                                previous_close = float(stock_prices.loc[resilience_previous_session])
                                target_close = float(stock_prices.loc[resilience_target_session])
                                if not np.isfinite(previous_close) or not np.isfinite(target_close) or previous_close <= 0:
                                    continue
                                stock_return = (target_close / previous_close - 1) * 100
                                stock_rows.append({
                                    "Stock": symbol.replace(".NS", ""),
                                    "Daily return %": stock_return,
                                    "Relative strength vs NIFTY (pp)": stock_return - resilience_nifty_return if pd.notna(resilience_nifty_return) else np.nan,
                                    "Microsector membership / zone": _stock_microsector_display(symbol.replace(".NS", "")),
                                    "Stage 2 B1/B2": stage2_lookup.get(symbol.replace(".NS", ""), "No current B1/B2 match"),
                                    "Data date": pd.to_datetime(resilience_target_session).strftime("%d %b %Y"),
                                })
                            stock_resilience_df = pd.DataFrame(stock_rows)
                            if not stock_resilience_df.empty:
                                stock_resilience_df = stock_resilience_df.sort_values(
                                    ["Relative strength vs NIFTY (pp)", "Daily return %"], ascending=[False, False], na_position="last"
                                )
                                st.markdown(f"**Performing stocks · {html.escape(stock_sector_choice)}**")
                                st.dataframe(_style_rotation_table(stock_resilience_df, zone_columns=("Microsector rotation zone",)), use_container_width=True, hide_index=True)
                                st.download_button(
                                    "⬇ Download performing stocks CSV",
                                    stock_resilience_df.to_csv(index=False).encode("utf-8-sig"),
                                    file_name="daily_performing_stocks.csv", mime="text/csv",
                                    key="download_daily_performing_stocks"
                                )
                            else:
                                st.info("No usable constituent daily prices were returned for this sector.")
                        else:
                            st.info("Stock-level daily drilldown will appear when sector constituent prices are available.")

                        # Combined Strength & Breakout Radar
                        # Built from the existing microsector constituent pipeline; no new data provider
                        # and no changes to the established rotation or screener calculations.
                        st.markdown("---")
                        st.markdown("## Combined Strength & Breakout Radar")
                        st.caption("Ranks unique stocks using daily relative strength, 1M/3M relative performance, microsector and broad-sector zones, daily/weekly 200 EMA position, volume confirmation and the existing NSE 500 Stage 2 B1/B2 results. This is a research ranking, not a buy signal.")

                        radar_source = pd.DataFrame(micro_stock_export_rows)
                        radar_rows = []
                        radar_stage_frame = st.session_state.get("nse500_rs_stage_results", pd.DataFrame())
                        radar_stage_lookup = {}
                        if isinstance(radar_stage_frame, pd.DataFrame) and {"Symbol", "Stage", "Base Setup"}.issubset(radar_stage_frame.columns):
                            radar_stage_valid = radar_stage_frame[
                                (radar_stage_frame["Stage"] == "Stage 2 · Uptrend")
                                & radar_stage_frame["Base Setup"].isin(["B1 · First base phase", "B2 · Second base phase"])
                            ]
                            radar_stage_lookup = dict(zip(
                                radar_stage_valid["Symbol"].astype(str).str.replace(".NS", "", regex=False),
                                radar_stage_valid["Base Setup"].astype(str)
                            ))

                        radar_group_to_sector = {
                            "Pharma": "Pharma", "Technology": "IT", "Industrials": "Infrastructure",
                            "Media & Services": "Media", "Financials": "Financial Services",
                            "Consumer": "Consumption", "Consumer Durables": "Consumption",
                            "Power": "Energy", "Auto": "Auto", "Construction": "Infrastructure",
                            "Real Estate": "Realty",
                        }
                        radar_sector_zones = st.session_state.get("master_sector_rotation_zones", {})
                        radar_zone_points = {"Leading": 15, "Improving": 10, "Weakening": 4, "Lagging": 0, "Insufficient data": 0}
                        radar_sector_points = {"Leading": 8, "Improving": 6, "Weakening": 2, "Lagging": 0}
                        if not radar_source.empty and "Stock" in radar_source.columns:
                            for symbol, memberships in radar_source.groupby("Stock", dropna=True):
                                memberships = memberships.copy()
                                memberships["Stock Rotation Zone"] = memberships["Stock Rotation Zone"].fillna("Insufficient data")
                                zone_rank = {"Leading": 0, "Improving": 1, "Weakening": 2, "Lagging": 3, "Insufficient data": 4}
                                memberships["_zone_rank"] = memberships["Stock Rotation Zone"].map(zone_rank).fillna(4)
                                memberships = memberships.sort_values(
                                    ["_zone_rank", "3M vs NIFTY 50 (pp)", "1M vs NIFTY 50 (pp)"],
                                    ascending=[True, False, False], na_position="last"
                                )
                                best = memberships.iloc[0]
                                group_names = sorted(set(memberships["Group"].dropna().astype(str)))
                                micro_names = sorted(set(memberships["Micro sector"].dropna().astype(str)))
                                micro_zones = sorted(set(memberships["Stock Rotation Zone"].dropna().astype(str)), key=lambda z: zone_rank.get(z, 4))
                                main_sectors = sorted({radar_group_to_sector[g] for g in group_names if g in radar_group_to_sector})
                                main_sector = main_sectors[0] if len(main_sectors) == 1 else ("Multiple" if main_sectors else "Not mapped")
                                main_zone = radar_sector_zones.get(main_sector) if main_sector not in ("Multiple", "Not mapped") else None
                                daily_return = pd.to_numeric(best.get("1D %"), errors="coerce")
                                nifty_day = pd.to_numeric(resilience_nifty_return, errors="coerce")
                                daily_rs = daily_return - nifty_day if pd.notna(daily_return) and pd.notna(nifty_day) else np.nan
                                rs1m = pd.to_numeric(best.get("1M vs NIFTY 50 (pp)"), errors="coerce")
                                rs3m = pd.to_numeric(best.get("3M vs NIFTY 50 (pp)"), errors="coerce")
                                weekly_gap = pd.to_numeric(best.get("Weekly 200 EMA distance (%)"), errors="coerce")
                                daily_gap = pd.to_numeric(best.get("Daily 200 EMA distance (%)"), errors="coerce")
                                # Keep daily and weekly trend alignment separate from the score.
                                if pd.notna(daily_gap) and pd.notna(weekly_gap):
                                    if daily_gap >= 0 and weekly_gap >= 0:
                                        ema_alignment = "Bullish aligned"
                                    elif daily_gap >= 0 and weekly_gap < 0:
                                        ema_alignment = "Early recovery"
                                    elif daily_gap < 0 and weekly_gap >= 0:
                                        ema_alignment = "Pullback"
                                    else:
                                        ema_alignment = "Bearish aligned"
                                else:
                                    ema_alignment = "Insufficient data"
                                volume_ratio = pd.to_numeric(best.get("Volume vs 20D avg"), errors="coerce")
                                micro_zone = str(best.get("Stock Rotation Zone", "Insufficient data"))
                                daily_signal = str(best.get("Daily 200 EMA signal", "Unavailable"))
                                weekly_signal = str(best.get("Weekly 200 EMA signal", "Unavailable"))
                                stage_setup = radar_stage_lookup.get(str(symbol).replace(".NS", ""), "No current B1/B2 match")

                                daily_points = float(np.clip(5 + daily_rs * 1.5, 0, 10)) if pd.notna(daily_rs) else 0
                                rs1m_points = float(np.clip((rs1m + 10) / 20 * 12, 0, 12)) if pd.notna(rs1m) else 0
                                rs3m_points = float(np.clip((rs3m + 10) / 20 * 12, 0, 12)) if pd.notna(rs3m) else 0
                                micro_points = radar_zone_points.get(micro_zone, 0)
                                sector_points = radar_sector_points.get(main_zone, 4 if main_sector == "Not mapped" else 0)
                                if pd.notna(weekly_gap):
                                    weekly_points = 15 if 0 < weekly_gap <= 8 else 10 if 8 < weekly_gap <= 12 else 5 if weekly_gap > 12 else 0
                                else:
                                    weekly_points = 0
                                daily_ema_points = 8 if "Fresh cross above" in daily_signal else 5 if "Above 200 EMA" in daily_signal else 0
                                volume_points = 10 if pd.notna(volume_ratio) and volume_ratio >= 1.5 else 7 if pd.notna(volume_ratio) and volume_ratio >= 1.2 else 3 if pd.notna(volume_ratio) and volume_ratio >= 1 else 0
                                stage_points = 10 if stage_setup in ("B1 · First base phase", "B2 · Second base phase") else 0
                                score = round(daily_points + rs1m_points + rs3m_points + micro_points + sector_points + weekly_points + daily_ema_points + volume_points + stage_points, 1)
                                fresh_daily_cross = "Fresh cross above" in daily_signal
                                fresh_weekly_cross = "Fresh cross above" in weekly_signal

                                # Explicit trend-priority layer; this does not alter the existing score.
                                high_conviction_trend = (
                                    ema_alignment == "Bullish aligned"
                                    and micro_zone == "Leading"
                                    and main_zone == "Leading"
                                )
                                trend_priority = (
                                    "A · High-conviction trend" if high_conviction_trend
                                    else "B · Bullish / partial confirmation" if ema_alignment == "Bullish aligned"
                                    else "C · Developing / mixed trend"
                                )
                                # Early Recovery watchlist is intentionally strict: a fresh daily
                                # cross above Daily 200 EMA while price remains below Weekly 200 EMA.
                                early_recovery_watch = (
                                    fresh_daily_cross and pd.notna(daily_gap) and daily_gap >= 0
                                    and pd.notna(weekly_gap) and weekly_gap < 0
                                )
                                # Classify fresh breakouts by distance from the EMA(s) actually crossed.
                                crossed_ema_gaps = []
                                if fresh_daily_cross and pd.notna(daily_gap):
                                    crossed_ema_gaps.append(float(daily_gap))
                                if fresh_weekly_cross and pd.notna(weekly_gap):
                                    crossed_ema_gaps.append(float(weekly_gap))
                                if early_recovery_watch:
                                    breakout_class = "Early recovery · Daily cross"
                                elif crossed_ema_gaps:
                                    # A fresh crossover can still be extended versus the other
                                    # 200 EMA, so use the larger positive Daily/Weekly distance.
                                    positive_ema_gaps = [
                                        float(gap) for gap in (daily_gap, weekly_gap)
                                        if pd.notna(gap) and float(gap) > 0
                                    ]
                                    max_extension_gap = max(positive_ema_gaps) if positive_ema_gaps else max(crossed_ema_gaps)
                                    if max_extension_gap > 12:
                                        breakout_class = "Extended breakout · Avoid chasing"
                                    elif max_extension_gap > 8:
                                        breakout_class = "Fresh breakout · Stretched"
                                    else:
                                        breakout_class = "Fresh breakout · Healthy"
                                else:
                                    breakout_class = "No fresh breakout"

                                if fresh_daily_cross or fresh_weekly_cross:
                                    radar_status = "Fresh EMA Cross"
                                elif (micro_zone in ("Weakening", "Lagging") or main_zone in ("Weakening", "Lagging")) and score >= 55:
                                    radar_status = "Strong but Weakening"
                                elif (pd.notna(weekly_gap) and weekly_gap > 12) or (pd.notna(daily_gap) and daily_gap > 12):
                                    radar_status = "Extended · Avoid Chasing"
                                elif score >= 65:
                                    radar_status = "Strong & Improving"
                                else:
                                    radar_status = "Developing / Monitor"
                                radar_rows.append({
                                    "Rank score": score, "Signal": radar_status, "Stock": str(symbol).replace(".NS", ""),
                                    "Daily return %": daily_return, "Daily RS vs NIFTY (pp)": daily_rs,
                                    "1M RS vs NIFTY 50 (pp)": rs1m, "3M RS vs NIFTY 50 (pp)": rs3m,
                                    "Microsector": "; ".join(micro_names), "Microsector zone": "; ".join(micro_zones),
                                    "Main sector": main_sector, "Main sector zone": main_zone or ("Not mapped · micro-sector only" if main_sector == "Not mapped" else "Unavailable"),
                                    "Daily 200 EMA distance (%)": daily_gap, "Daily 200 EMA signal": daily_signal,
                                    "Weekly 200 EMA distance (%)": weekly_gap, "Weekly 200 EMA signal": weekly_signal,
                                    "EMA Alignment": ema_alignment,
                                    "Trend priority": trend_priority,
                                    "Early Recovery watch": "Yes · Fresh Daily cross, below Weekly 200 EMA" if early_recovery_watch else "No",
                                    "Breakout classification": breakout_class,
                                    "EMA cross timeframe": "Daily + Weekly" if fresh_daily_cross and fresh_weekly_cross else "Fresh Daily" if fresh_daily_cross else "Fresh Weekly" if fresh_weekly_cross else "No fresh cross",
                                    "Overextension risk": "⚠ >12% above Daily & Weekly 200 EMA" if pd.notna(daily_gap) and daily_gap > 12 and pd.notna(weekly_gap) and weekly_gap > 12 else "⚠ >12% above Daily 200 EMA" if pd.notna(daily_gap) and daily_gap > 12 else "⚠ >12% above Weekly 200 EMA" if pd.notna(weekly_gap) and weekly_gap > 12 else "Within 12% / below / unavailable",
                                    "Broad-sector headwind": "⚠ Microsector strong, broad sector Lagging" if micro_zone in ("Leading", "Improving") and main_zone == "Lagging" else "No lagging-sector conflict",
                                    "Volume vs 20D avg": volume_ratio, "Stage 2 B1/B2": stage_setup,
                                    "Data date": best.get("Zone entry date") if False else (resilience_date or "Unavailable"),
                                })
                        radar_df = pd.DataFrame(radar_rows)
                        if not radar_df.empty:
                            radar_df = radar_df.sort_values(
                                ["Rank score", "Daily RS vs NIFTY (pp)", "3M RS vs NIFTY 50 (pp)"],
                                ascending=[False, False, False], na_position="last"
                            ).reset_index(drop=True)
                            radar_df.insert(0, "Rank", np.arange(1, len(radar_df) + 1))
                            radar_view_choice = st.selectbox(
                                "Radar research view",
                                ["Full ranked list", "High-conviction trend", "Early Recovery watchlist", "Fresh vs Extended breakouts"],
                                key="combined_strength_research_view",
                                help="Focused views use the same underlying stock universe and unchanged score calculations."
                            )
                            radar_signal_choice = st.multiselect(
                                "Filter radar signals",
                                ["Strong & Improving", "Fresh EMA Cross", "Strong but Weakening", "Extended · Avoid Chasing", "Developing / Monitor"],
                                default=["Strong & Improving", "Fresh EMA Cross", "Strong but Weakening"],
                                key="combined_strength_signal_filter"
                            )
                            radar_search = st.text_input("Search stock / sector / microsector", key="combined_strength_search")
                            radar_view = (
                                radar_df[radar_df["Signal"].isin(radar_signal_choice)].copy()
                                if radar_view_choice == "Full ranked list"
                                else radar_df.copy()
                            )
                            if radar_view_choice == "High-conviction trend":
                                radar_view = radar_view[radar_view["Trend priority"] == "A · High-conviction trend"]
                            elif radar_view_choice == "Early Recovery watchlist":
                                radar_view = radar_view[radar_view["Early Recovery watch"].str.startswith("Yes")]
                            elif radar_view_choice == "Fresh vs Extended breakouts":
                                radar_view = radar_view[radar_view["Breakout classification"] != "No fresh breakout"]
                            # Put the highest-confirmation combination first without changing the score or Rank.
                            priority_order = {
                                "A · High-conviction trend": 0,
                                "B · Bullish / partial confirmation": 1,
                                "C · Developing / mixed trend": 2,
                            }
                            radar_view["_priority_order"] = radar_view["Trend priority"].map(priority_order).fillna(3)
                            radar_view = radar_view.sort_values(
                                ["_priority_order", "Rank score"], ascending=[True, False]
                            ).drop(columns=["_priority_order"])
                            if radar_search.strip():
                                radar_mask = radar_view.astype(str).apply(
                                    lambda col: col.str.contains(radar_search.strip(), case=False, na=False)
                                ).any(axis=1)
                                radar_view = radar_view[radar_mask]
                            radar_view.insert(0, "Filtered rank", np.arange(1, len(radar_view) + 1))
                            st.caption(f"{len(radar_df)} unique stocks ranked · {len(radar_view)} shown · View: {radar_view_choice}. High-conviction trend = Bullish aligned + Leading microsector + Leading broad sector. Early Recovery watch = fresh Daily 200 EMA cross while still below Weekly 200 EMA. Fresh breakout distance considers both positive Daily and Weekly 200 EMA gaps: Healthy ≤8%, Stretched >8–12%, Extended >12%; Early Recovery is shown separately. Filtered rank is the visible-list position; Rank is the overall-universe position. EMA Alignment compares the stock close independently with its Daily and Weekly 200 EMA: Bullish aligned = above both; Early recovery = above Daily but below Weekly; Pullback = below Daily but above Weekly; Bearish aligned = below both. Missing either EMA is marked Insufficient data. Daily RS compares today's stock return with NIFTY today, while 1M/3M RS compares medium-term performance with NIFTY 50. Data session: {resilience_date or 'unavailable'}. Multiple microsector memberships are combined into one stock row.")
                            radar_display_cols = [
                                "Filtered rank", "Rank", "Rank score", "Signal", "Stock", "Trend priority", "EMA Alignment",
                                "Early Recovery watch", "Breakout classification", "Daily return %", "Daily RS vs NIFTY (pp)",
                                "1M RS vs NIFTY 50 (pp)", "3M RS vs NIFTY 50 (pp)", "Microsector",
                                "Microsector zone", "Main sector", "Main sector zone", "Broad-sector headwind",
                                "Daily 200 EMA distance (%)", "Weekly 200 EMA distance (%)", "Overextension risk",
                                "EMA cross timeframe", "Volume vs 20D avg", "Stage 2 B1/B2"
                            ]
                            radar_display_cols = [column for column in radar_display_cols if column in radar_view.columns]
                            st.dataframe(
                                _style_rotation_table(radar_view[radar_display_cols], zone_columns=("Microsector zone", "Main sector zone")),
                                use_container_width=True, hide_index=True, height=520
                            )
                            if radar_view_choice == "High-conviction trend":
                                st.success(f"{len(radar_view)} stock(s) meet all three trend-confirmation conditions.")
                            elif radar_view_choice == "Early Recovery watchlist":
                                st.info(f"{len(radar_view)} stock(s) have a fresh Daily 200 EMA cross while remaining below Weekly 200 EMA.")
                            elif radar_view_choice == "Fresh vs Extended breakouts":
                                healthy_count = int(radar_view["Breakout classification"].eq("Fresh breakout · Healthy").sum())
                                stretched_count = int(radar_view["Breakout classification"].eq("Fresh breakout · Stretched").sum())
                                extended_count = int(radar_view["Breakout classification"].eq("Extended breakout · Avoid chasing").sum())
                                st.caption(f"Healthy: {healthy_count} · Stretched: {stretched_count} · Extended: {extended_count}")
                            risk_count = int(radar_view["Overextension risk"].str.startswith("⚠").sum()) if not radar_view.empty else 0
                            headwind_count = int(radar_view["Broad-sector headwind"].str.startswith("⚠").sum()) if not radar_view.empty else 0
                            if risk_count:
                                st.warning(f"{risk_count} displayed stock(s) are more than 12% above at least one 200 EMA. Check the Daily/Weekly columns and avoid treating a high score as an entry signal.")
                            if headwind_count:
                                st.info(f"{headwind_count} displayed stock(s) have a Leading/Improving microsector but a Lagging broad sector — a broad-market headwind to keep in view.")
                            st.download_button(
                                "⬇ Download Combined Strength & Breakout Radar CSV",
                                radar_view.to_csv(index=False).encode("utf-8-sig"),
                                file_name="combined_strength_breakout_radar.csv", mime="text/csv",
                                key="download_combined_strength_breakout_radar"
                            )
                            with st.expander("How the ranking score is calculated", expanded=False):
                                st.markdown(
                                    "- Daily relative strength vs NIFTY: 10 points\n"
                                    "- 1M and 3M relative strength vs NIFTY 50: 12 points each\n"
                                    "- Microsector rotation zone: 15 points\n"
                                    "- Broad-sector rotation zone: 8 points\n"
                                    "- Weekly 200 EMA position: 15 points (preferred 0–8% above EMA)\n"
                                    "- Daily 200 EMA confirmation: 8 points\n"
                                    "- Volume vs prior 20-day average: 10 points\n"
                                    "- NSE 500 Stage 2 B1/B2 confirmation: 10 points\n\n"
                                    "Unavailable inputs receive zero points; they are not estimated. The score is a transparent ranking aid, not a probability of profit."
                                )
                        else:
                            st.info("The Combined Strength & Breakout Radar will populate when the microsector constituent pipeline returns usable stock data.")

                        # Capture one dated snapshot per ISO week. Friday after market close is automatic;
                        # the button also allows an initial baseline to be saved immediately.
                        sector_history_frame = sector_export.copy() if "sector_export" in locals() else pd.DataFrame(sector_rows)
                        ist_now = datetime.now(ZoneInfo("Asia/Kolkata"))
                        history_configured = _rotation_history_headers() is not None
                        manual_history_save = st.button(
                            "Save weekly history snapshot now",
                            key="save_weekly_rotation_history",
                            help="Saves the current sector, micro-sector and constituent-stock tables to the repository."
                        )
                        auto_history_due = ist_now.weekday() == 4 and (ist_now.hour, ist_now.minute) >= (15, 45)
                        if manual_history_save or auto_history_due:
                            ok, history_message = save_weekly_rotation_snapshot(
                                sector_history_frame, micro_export, micro_stock_export,
                                force=manual_history_save or auto_history_due
                            )
                            if ok:
                                st.success(history_message)
                            else:
                                st.warning(history_message)

                            # Capture the exact adjusted daily OHLCV inputs separately from
                            # the human-readable weekly summary. This is audit-only and does
                            # not feed or alter any live score, breadth, zone or ranking.
                            try:
                                history_token = str(st.secrets["MARKET_HISTORY_GITHUB_TOKEN"]).strip()
                                # Use explicit, NSE-verified current symbols for this audit-only
                                # snapshot. The live micro_raw download and live calculations stay
                                # on their existing legacy ticker inputs.
                                _price_alias_path = Path(__file__).resolve().parent / "data" / "price_symbol_alias_map.csv"
                                _price_aliases = load_price_symbol_aliases(_price_alias_path)
                                _audit_tickers = sorted({map_price_symbol(ticker, _price_aliases) for ticker in micro_tickers})
                                _audit_raw = yf.download(
                                    _audit_tickers, period="1y", interval="1d", group_by="ticker",
                                    auto_adjust=True, progress=False, threads=False
                                )

                                def _extract_audit_ticker(raw, ticker):
                                    if raw is None or raw.empty:
                                        return pd.DataFrame()
                                    if isinstance(raw.columns, pd.MultiIndex):
                                        if (ticker, "Close") in raw.columns:
                                            return raw[ticker].copy()
                                        if ("Close", ticker) in raw.columns:
                                            return raw.xs(ticker, axis=1, level=1).copy()
                                        return pd.DataFrame()
                                    return raw.copy() if len(_audit_tickers) == 1 else pd.DataFrame()

                                snapshot_parts = []
                                for _price_ticker in _audit_tickers:
                                    _part = _extract_audit_ticker(_audit_raw, _price_ticker)
                                    _required_ohlcv = ["Open", "High", "Low", "Close", "Volume"]
                                    if _part.empty or not set(_required_ohlcv).issubset(_part.columns):
                                        # Retry only symbols omitted by the batch response. Never
                                        # fill, estimate, or synthesize a missing OHLCV value.
                                        try:
                                            _retry_raw = yf.download(
                                                _price_ticker, period="1y", interval="1d",
                                                auto_adjust=True, progress=False, threads=False
                                            )
                                            _part = _extract_audit_ticker(_retry_raw, _price_ticker)
                                        except Exception:
                                            _part = pd.DataFrame()
                                    if _part.empty or not set(_required_ohlcv).issubset(_part.columns):
                                        continue
                                    _part = _part.rename_axis("Date").reset_index()
                                    _date_col = "Date" if "Date" in _part.columns else _part.columns[0]
                                    _part = _part.rename(columns={_date_col: "Date"})
                                    _part["Symbol"] = _price_ticker
                                    _part = _part.dropna(subset=["Date", *_required_ohlcv])
                                    if not _part.empty:
                                        snapshot_parts.append(_part[["Date", "Symbol", *_required_ohlcv]])
                                if not snapshot_parts:
                                    raise ValueError("No daily OHLCV rows were available for the ranking audit snapshot.")
                                _snapshot_frame = pd.concat(snapshot_parts, ignore_index=True)
                                _snapshot_as_of = pd.to_datetime(_snapshot_frame["Date"], errors="coerce").max()
                                if pd.isna(_snapshot_as_of):
                                    raise ValueError("The downloaded price history has no valid as-of date.")
                                _snapshot_result = save_ranking_snapshot_to_github(
                                    _snapshot_frame,
                                    token=history_token,
                                    repository=ROTATION_HISTORY_REPO,
                                    branch=ROTATION_HISTORY_BRANCH,
                                    path="data/ranking_invariance_snapshot.json",
                                    as_of=_snapshot_as_of.strftime("%Y-%m-%d"),
                                )
                                st.success(
                                    "Ranking audit OHLCV snapshot saved · "
                                    f"{_snapshot_result['symbol_count']} symbols · "
                                    f"{_snapshot_result['row_count']:,} rows · "
                                    f"SHA-256 {_snapshot_result['sha256'][:12]}…"
                                )
                            except Exception as _snapshot_error:
                                st.warning(
                                    "Ranking audit snapshot was not saved; live dashboard calculations "
                                    f"are unaffected. Reason: {_snapshot_error.__class__.__name__}: {_snapshot_error}."
                                )
                        elif not history_configured:
                            st.info("Weekly history is ready to enable. Add MARKET_HISTORY_GITHUB_TOKEN to Streamlit Secrets; the dashboard will continue working without it.")
                        history_data, history_sha, history_error = _rotation_history_read() if history_configured else (None, None, None)
                        if history_error:
                            st.warning(history_error)
                        elif history_data and history_data.get("snapshots"):
                            st.caption(f"Weekly archive: {len(history_data['snapshots'])} saved week(s) · latest {history_data['snapshots'][-1].get('week', 'unknown')}")
                            if len(history_data["snapshots"]) >= 2:
                                previous_snapshot, latest_snapshot = history_data["snapshots"][-2:]
                                st.subheader("Week-on-week rotation transitions")
                                st.caption(f"Comparing {previous_snapshot.get('week')} → {latest_snapshot.get('week')}. Zone rules are unchanged; transitions are calculated from archived weekly snapshots.")
                                old_micro = pd.DataFrame(previous_snapshot.get("micro_sector_rotation", []))
                                new_micro = pd.DataFrame(latest_snapshot.get("micro_sector_rotation", []))
                                if not old_micro.empty and not new_micro.empty and {"Micro sector", "Zone"}.issubset(old_micro.columns) and {"Micro sector", "Zone"}.issubset(new_micro.columns):
                                    micro_changes = old_micro[["Micro sector", "Zone"]].merge(
                                        new_micro[["Micro sector", "Zone"]], on="Micro sector", suffixes=(" previous", " current")
                                    )
                                    micro_changes = micro_changes[micro_changes["Zone previous"] != micro_changes["Zone current"]].copy()
                                    micro_changes["Transition"] = micro_changes["Zone previous"] + " → " + micro_changes["Zone current"]
                                    priority_changes = micro_changes[micro_changes["Transition"].isin(["Improving → Leading", "Lagging → Improving"])]
                                    if not priority_changes.empty:
                                        st.dataframe(_style_rotation_table(priority_changes[["Micro sector", "Transition"]], transition_columns=("Transition",)), use_container_width=True, hide_index=True)
                                    else:
                                        st.info("No Improving → Leading or Lagging → Improving micro-sector transitions between these two archived weeks.")
                                    with st.expander("All micro-sector zone changes", expanded=False):
                                        st.dataframe(_style_rotation_table(micro_changes[["Micro sector", "Transition"]], transition_columns=("Transition",)), use_container_width=True, hide_index=True)
                                old_stocks = pd.DataFrame(previous_snapshot.get("micro_sector_stocks", []))
                                new_stocks = pd.DataFrame(latest_snapshot.get("micro_sector_stocks", []))
                                stock_keys = {"Stock", "1M vs NIFTY 50 (pp)", "3M vs NIFTY 50 (pp)"}
                                if not old_stocks.empty and not new_stocks.empty and stock_keys.issubset(old_stocks.columns) and stock_keys.issubset(new_stocks.columns):
                                    def _archived_stock_zone(frame):
                                        out = frame.copy()
                                        r1 = pd.to_numeric(out["1M vs NIFTY 50 (pp)"], errors="coerce")
                                        r3 = pd.to_numeric(out["3M vs NIFTY 50 (pp)"], errors="coerce")
                                        out["Archived stock zone"] = np.select(
                                            [(r3 >= 0) & (r1 >= 0), (r3 >= 0) & (r1 < 0), (r3 < 0) & (r1 >= 0)],
                                            ["Leading", "Weakening", "Improving"], default="Lagging"
                                        )
                                        return out
                                    old_s = _archived_stock_zone(old_stocks)[["Stock", "Micro sector", "Archived stock zone"]]
                                    new_s = _archived_stock_zone(new_stocks)[["Stock", "Micro sector", "Archived stock zone"]]
                                    stock_changes = old_s.merge(new_s, on=["Stock", "Micro sector"], suffixes=(" previous", " current"))
                                    stock_changes = stock_changes[stock_changes["Archived stock zone previous"] != stock_changes["Archived stock zone current"]].copy()
                                    stock_changes["Transition"] = stock_changes["Archived stock zone previous"] + " → " + stock_changes["Archived stock zone current"]
                                    priority_stocks = stock_changes[stock_changes["Transition"].isin(["Improving → Leading", "Lagging → Improving"])]
                                    st.markdown("**Stocks entering Leading or Improving**")
                                    if priority_stocks.empty:
                                        st.info("No constituent stocks made either priority transition between these two archived weeks.")
                                    else:
                                        st.dataframe(_style_rotation_table(priority_stocks[["Micro sector", "Stock", "Transition"]], transition_columns=("Transition",)), use_container_width=True, hide_index=True)
                                    with st.expander("All constituent stock zone changes", expanded=False):
                                        st.dataframe(_style_rotation_table(stock_changes[["Micro sector", "Stock", "Transition"]], transition_columns=("Transition",)), use_container_width=True, hide_index=True)
                        download_cols = st.columns(2)
                        with download_cols[0]:
                            st.download_button(
                                "⬇ Micro Sector Rotation CSV", micro_export.to_csv(index=False).encode("utf-8-sig"),
                                file_name="micro_sector_rotation_dashboard.csv", mime="text/csv", key="download_micro_sector_rotation_csv"
                            )
                        with download_cols[1]:
                            st.download_button(
                                "⬇ Micro-sector Stocks CSV", micro_stock_export.to_csv(index=False).encode("utf-8-sig"),
                                file_name="micro_sector_constituent_stocks.csv", mime="text/csv", key="download_micro_sector_stocks_csv"
                            )
                        latest_dates = [s.index[-1] for s in [bench] if not s.empty]
                        asof = pd.Timestamp(latest_dates[0]).strftime("%d %b %Y") if latest_dates else "date unavailable"
                        st.markdown(f"**Data date:** {asof} · **Micro sectors available:** {len(micro_df)} · **Constituent prices fetched:** {len(micro_tickers)-1}")
                        st.markdown("### What changed · Where money is moving")
                        micro_period = st.segmented_control("Theme movement period", ["1D", "1W", "1M", "3M", "6M"], default="1D", key="micro_movers_period")
                        micro_climbers = micro_df.sort_values(micro_period + " %", ascending=False).head(6)
                        micro_fallers = micro_df.sort_values(micro_period + " %", ascending=True).head(6)
                        mc, mf = st.columns(2, gap="medium")
                        for panel, heading, frame, panel_color in [
                            (mc, "CLIMBERS", micro_climbers, "#329b72"),
                            (mf, "FALLERS", micro_fallers, "#c56b72"),
                        ]:
                            with panel:
                                st.markdown(f'<div style="font-size:12px;font-weight:800;letter-spacing:1px;color:{panel_color};margin:4px 0 8px;">{heading}</div>', unsafe_allow_html=True)
                                for rank_no, (_, theme_row) in enumerate(frame.iterrows(), 1):
                                    move = float(theme_row[micro_period + " %"])
                                    st.markdown(
                                        f'<div style="display:flex;justify-content:space-between;gap:8px;padding:9px 10px;border-bottom:1px solid rgba(130,145,135,.25);">'
                                        f'<b>{rank_no}. {html.escape(str(theme_row["Micro sector"]))}</b>'
                                        f'<span style="font-weight:800;color:{panel_color};">{move:+.2f}%</span></div>',
                                        unsafe_allow_html=True,
                                    )
                        rank_metric = st.segmented_control("Rank leading micro sectors by", options=["Score", "1D %", "1W %", "1M %", "3M %", "6M %", "1Y %"], default="Score", key="micro_rank_mode")
                        rank_col = rank_metric if rank_metric in micro_df.columns else "Score"
                        ranked = micro_df.sort_values(rank_col, ascending=False).head(6)
                        st.subheader("Leading micro sectors")
                        cards = st.columns(2)
                        for idx, (_, row) in enumerate(ranked.iterrows()):
                            with cards[idx % 2]:
                                zone_color = {"Leading":"#198754","Improving":"#2864c5","Weakening":"#c27c16","Lagging":"#c92a2a"}.get(row["Zone"], "#64748b")
                                metric_html = "".join(
                                    f'<div><small>{label}</small><br><b style="color:{("#198754" if value >= 0 else "#c92a2a")}">{value:+.1f}%</b></div>'
                                    for label, value in [("1M", row["1M %"]), ("3M", row["3M %"]), ("6M", row["6M %"])]
                                )
                                card_html = (
                                    f'<div style="border:1px solid #5b5747;border-radius:16px;padding:15px;margin-bottom:12px;background:#171d1b;color:#f2f0e8;">'
                                    f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">'
                                    f'<span style="background:#d7b967;color:#20251f;border-radius:999px;padding:4px 10px;font-weight:800;">#{idx+1}</span>'
                                    f'<span style="border:1px solid {zone_color};color:{zone_color};border-radius:999px;padding:3px 10px;font-weight:700;">{html.escape(str(row["Zone"]))}</span></div>'
                                    f'<h3 style="margin:12px 0 4px;color:#f2f0e8;">{html.escape(str(row["Micro sector"]))}</h3>'
                                    f'<div style="opacity:.75;font-size:13px;">{html.escape(str(row["Group"]))} · {int(row["Stocks available"])} stocks · Score {int(row["Score"])}</div>'
                                    f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:5px;margin-top:14px;">{metric_html}</div></div>'
                                )
                                st.markdown(card_html, unsafe_allow_html=True)
                                hist = micro_histories.get(row["Micro sector"], pd.Series(dtype=float))
                                if len(hist) > 2:
                                    spark = go.Figure(go.Scatter(x=hist.index, y=hist.values, mode="lines", line=dict(color="#198754" if hist.iloc[-1] >= hist.iloc[-min(22,len(hist))] else "#c92a2a", width=2), fill="tozeroy"))
                                    spark.update_layout(height=75, margin=dict(l=0,r=0,t=0,b=0), showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False), template="plotly_white")
                                    st.plotly_chart(spark, use_container_width=True, config={"displayModeBar":False}, key=f"micro_spark_{idx}")
                        st.subheader("Rotation zones")
                        zone_counts = micro_df["Zone"].value_counts()
                        zone_cols = st.columns(4)
                        zone_text = {"Leading":"Outperforming over 3M and gaining relative ground over 1M","Improving":"Behind over 3M, but gaining over 1M","Weakening":"Ahead over 3M, but losing relative ground over 1M","Lagging":"Behind over both 3M and 1M"}
                        zone_colors = {"Leading":"#198754","Improving":"#2864c5","Weakening":"#c27c16","Lagging":"#c92a2a"}
                        for j, zone in enumerate(["Leading","Improving","Weakening","Lagging"]):
                            with zone_cols[j]:
                                st.markdown(f'<div style="border-top:4px solid {zone_colors[zone]};border-radius:12px;padding:12px;border-left:1px solid #dbe2ea;border-right:1px solid #dbe2ea;border-bottom:1px solid #dbe2ea;"><b style="color:{zone_colors[zone]}">{zone} · {int(zone_counts.get(zone,0))}</b><div style="font-size:13px;margin-top:8px;opacity:.8;">{zone_text[zone]}</div></div>', unsafe_allow_html=True)
                        st.subheader("All micro sectors · current rotation status")
                        zone_filter = st.selectbox("Filter micro sectors by rotation zone", ["All zones", "Leading", "Improving", "Weakening", "Lagging"], key="micro_zone_filter")
                        zone_view = micro_df if zone_filter == "All zones" else micro_df[micro_df["Zone"] == zone_filter]
                        display_cols = ["Micro sector", "Zone entry date", "Days in current zone", "Group", "Zone", "Score", "1W %", "1M %", "3M %", "6M %", "1Y %", "50 EMA breadth %", "Weekly positive breadth %", "Weekly strong breadth %", "Above 20 DMA %", "Above 50 DMA %", "20 DMA breadth change (pp)", "50 DMA breadth change (pp)", "Avg. distance from Weekly 200 EMA (%)", "Stocks in preferred 3–8% zone (%)", "Stocks above Weekly 200 EMA (%)", "Weekly 200 EMA status", "Stocks available"]
                        st.dataframe(_style_rotation_table(zone_view[display_cols].sort_values("Score", ascending=False), zone_columns=("Zone",)), use_container_width=True, hide_index=True)
                        st.subheader("Visual ranking · micro-sectors with improving breadth")
                        micro_breadth_rank = micro_df.copy()
                        micro_breadth_rank["Breadth improvement score (pp)"] = micro_breadth_rank[["20 DMA breadth change (pp)", "50 DMA breadth change (pp)"]].mean(axis=1)
                        micro_breadth_rank = micro_breadth_rank.dropna(subset=["Breadth improvement score (pp)"]).sort_values("Breadth improvement score (pp)", ascending=False).head(10)
                        if not micro_breadth_rank.empty:
                            micro_breadth_chart = px.bar(
                                micro_breadth_rank.sort_values("Breadth improvement score (pp)", ascending=True),
                                x=["20 DMA breadth change (pp)", "50 DMA breadth change (pp)"],
                                y="Micro sector", orientation="h", barmode="group",
                                title="Micro-sector constituent participation · latest session vs five sessions earlier",
                                labels={"value":"Breadth change (percentage points)", "variable":"Breadth measure"},
                                template="plotly_white",
                                color_discrete_sequence=["#16a085", "#3b82f6"],
                            )
                            micro_breadth_chart.add_vline(x=0, line_color="#64748b", line_dash="dash")
                            micro_breadth_chart.update_layout(height=max(360, 42 * len(micro_breadth_rank)), margin=dict(l=8,r=12,t=55,b=35), legend_title_text="", yaxis_title="", xaxis_title="Change in breadth (percentage points)")
                            st.plotly_chart(micro_breadth_chart, use_container_width=True, config={"displaylogo":False}, key="micro_sector_breadth_improvement_ranking")
                            st.caption("Top 10 micro-sectors ranked by average 20 DMA and 50 DMA breadth improvement. Positive bars indicate broader participation than five sessions earlier. This is a separate confirmation layer and does not alter the micro-sector Score or Zone.")
                        else:
                            st.info("Insufficient constituent history to rank micro-sector breadth improvement.")
                        st.markdown("**Top micro-sectors · improving breadth detail**")
                        st.dataframe(micro_breadth_rank.sort_values("Breadth improvement score (pp)", ascending=False), use_container_width=True, hide_index=True)
                        st.subheader("Confirmation layer · micro-sector money flow and volume")
                        st.caption("Average constituent MFI 14 and latest volume versus each stock's prior 20-session average. NSDL FPI is shown only as parent-industry context where an explicit mapping exists; it is not represented as direct micro-sector flow. These fields do not change the existing composite Score or Zone.")
                        micro_confirmation_cols = ["Micro sector", "Group", "Zone", "Weekly positive breadth %", "Weekly strong breadth %", "Above 20 DMA %", "Above 50 DMA %", "20 DMA breadth change (pp)", "50 DMA breadth change (pp)", "Avg. distance from Weekly 200 EMA (%)", "Stocks in preferred 3–8% zone (%)", "Stocks above Weekly 200 EMA (%)", "Weekly 200 EMA status", "Average MFI 14", "Average volume vs 20D", "Flow confirmation", "Volume confirmation", "FPI parent industry context (₹ Cr)", "FPI context mapping"]
                        st.dataframe(_style_rotation_table(micro_df[micro_confirmation_cols].sort_values("Average MFI 14", ascending=False, na_position="last"), zone_columns=("Zone",)), use_container_width=True, hide_index=True)
                        st.caption("This list shows every available micro sector in each rotation zone—not only the top six cards.")
            
                        st.subheader("Rotation map: every micro sector against NIFTY 50")
                        map_df = micro_df.dropna(subset=["3M vs NIFTY 50 (pp)", "1M vs NIFTY 50 (pp)"]).copy()
                        if not map_df.empty:
                            map_fig = px.scatter(map_df, x="3M vs NIFTY 50 (pp)", y="1M vs NIFTY 50 (pp)", size="Stocks available", color="Zone", hover_name="Micro sector", hover_data=["Group","Score","1M %","3M %","6M %"], color_discrete_map=zone_colors, template="plotly_white", title="Relative return and momentum")
                            map_fig.add_vline(x=0,line_color="#9ca3af")
                            map_fig.add_hline(y=0,line_color="#9ca3af")
                            map_fig.update_layout(height=560, xaxis_title="3M return vs NIFTY 50 (percentage points)", yaxis_title="1M return vs NIFTY 50 (percentage points)", legend_title="Rotation zone")
                            st.plotly_chart(map_fig, use_container_width=True, config={"displaylogo":False}, key="micro_rotation_map")
                        st.subheader("Rotation signals · zone changes this week")
                        # Daily data may not include a prior saved weekly snapshot; compare latest zone with the zone five sessions ago where enough history exists.
                        signal_rows = []
                        for micro_name, (micro_group, symbols) in MICRO_SECTORS.items():
                            hist = micro_histories.get(micro_name)
                            if hist is None or len(hist) < 30 or bench.empty:
                                continue
                            b_aligned = pd.concat([hist.rename("sector"), bench.rename("bench")], axis=1).dropna()
                            if len(b_aligned) < 30:
                                continue
                            def _zone_at(pos):
                                curr = b_aligned.iloc[:pos+1]
                                if len(curr) < 22:
                                    return None
                                r1 = (curr["sector"].iloc[-1] / curr["sector"].iloc[-22] - 1) * 100 - (curr["bench"].iloc[-1] / curr["bench"].iloc[-22] - 1) * 100
                                r3 = (curr["sector"].iloc[-1] / curr["sector"].iloc[-min(64,len(curr))] - 1) * 100 - (curr["bench"].iloc[-1] / curr["bench"].iloc[-min(64,len(curr))] - 1) * 100
                                return "Leading" if r3 >= 0 and r1 >= 0 else "Weakening" if r3 >= 0 else "Improving" if r1 >= 0 else "Lagging"
                            old_zone = _zone_at(len(b_aligned)-6)
                            new_zone = _zone_at(len(b_aligned)-1)
                            if old_zone and new_zone and old_zone != new_zone:
                                signal_rows.append({"Micro sector":micro_name,"Group":micro_group,"Transition":f"{old_zone} → {new_zone}"})
                        if signal_rows:
                            signal_df = pd.DataFrame(signal_rows)
                            signal_cols = st.columns(2)
                            for j, (_, sr) in enumerate(signal_df.iterrows()):
                                with signal_cols[j % 2]:
                                    new_zone = sr["Transition"].split(" → ")[-1]
                                    zc = zone_colors[new_zone]
                                    st.markdown(f'<div style="border:2px solid {zc}66;border-radius:999px;padding:11px 15px;margin-bottom:8px;display:flex;flex-wrap:wrap;gap:8px;align-items:center;"><b>{html.escape(sr["Micro sector"])}</b><span style="color:{zc};font-weight:750;">{html.escape(sr["Transition"])}</span></div>', unsafe_allow_html=True)
                        else:
                            st.info("No zone changes detected across the latest five available sessions, or insufficient history to verify transitions.")
                        st.subheader("Group strength")
                        group_df = micro_df.groupby("Group", as_index=False).agg(**{"Average score":("Score","mean"),"Micro sectors":("Micro sector","count"),"Leading":("Zone",lambda s:int((s=="Leading").sum()))}).sort_values("Average score",ascending=False)
                        group_cols = st.columns(2)
                        for j, (_, gr) in enumerate(group_df.head(12).iterrows()):
                            with group_cols[j % 2]:
                                group_score = float(gr["Average score"])
                                group_name = html.escape(str(gr["Group"]))
                                group_leading = int(gr["Leading"])
                                group_count = int(gr["Micro sectors"])
                                st.markdown(
                                    f'<div style="border:1px solid #dbe2ea;border-radius:14px;padding:13px;margin-bottom:9px;">'
                                    f'<b>{group_name}</b><span style="float:right;font-size:20px;font-weight:800;">{group_score:.0f}</span>'
                                    f'<div style="height:7px;background:#e2e8f0;border-radius:99px;margin:8px 0;">'
                                    f'<div style="height:7px;width:{max(0,min(100,group_score)):.0f}%;background:linear-gradient(90deg,#60a5fa,#16a34a);border-radius:99px;"></div></div>'
                                    f'<small>{group_leading} of {group_count} leading · {group_count} micro sectors</small></div>',
                                    unsafe_allow_html=True,
                                )
                        st.subheader("Find a micro sector or stock")
                        choices = sorted(MICRO_SECTORS.keys())
                        chosen = st.selectbox("Select micro sector", choices, key="micro_sector_drilldown")
                        chosen_group, chosen_symbols = MICRO_SECTORS[chosen]
                        st.write(f"**{chosen}** · {chosen_group} · equal-weight basket")
                        drill_rows = []
                        stock_transition_rows = []
                        stock_zone_colors = {"Leading":"#198754","Improving":"#2864c5","Weakening":"#c27c16","Lagging":"#c92a2a"}
                        for symbol in chosen_symbols:
                            close = _micro_close(symbol)
                            if len(close) < 60:
                                continue
                            close = close.sort_index()
                            last = float(close.iloc[-1])
                            prev = float(close.iloc[-2])
                            e50_series = close.ewm(span=50, adjust=False, min_periods=50).mean()
                            e50 = e50_series.iloc[-1]
                            stock_aligned = pd.concat([close.rename("stock"), bench.rename("bench")], axis=1).dropna() if not bench.empty else pd.DataFrame()
                            def _stock_zone_at(aligned, pos):
                                current = aligned.iloc[:pos+1]
                                if len(current) < 22:
                                    return None
                                rel1 = (current["stock"].iloc[-1] / current["stock"].iloc[-22] - 1) * 100 - (current["bench"].iloc[-1] / current["bench"].iloc[-22] - 1) * 100
                                rel3 = (current["stock"].iloc[-1] / current["stock"].iloc[-min(64,len(current))] - 1) * 100 - (current["bench"].iloc[-1] / current["bench"].iloc[-min(64,len(current))] - 1) * 100
                                return "Leading" if rel3 >= 0 and rel1 >= 0 else "Weakening" if rel3 >= 0 else "Improving" if rel1 >= 0 else "Lagging"
                            current_zone = _stock_zone_at(stock_aligned, len(stock_aligned)-1) if len(stock_aligned) >= 22 else "Unclassified"
                            previous_zone = _stock_zone_at(stock_aligned, len(stock_aligned)-6) if len(stock_aligned) >= 27 else None
                            stock_zone_history = pd.Series(
                                [_stock_zone_at(stock_aligned, pos) for pos in range(len(stock_aligned))],
                                index=stock_aligned.index,
                            ) if len(stock_aligned) >= 64 else pd.Series(dtype="object")
                            stock_zone_days, stock_zone_entry = _zone_streak_details(stock_zone_history)
                            transition = f"{previous_zone} → {current_zone}" if previous_zone and current_zone and previous_zone != current_zone else "No zone change"
                            if previous_zone and current_zone and previous_zone != current_zone:
                                stock_transition_rows.append({"Stock":symbol.replace(".NS",""),"Transition":transition})
                            rel1_value = (last / float(close.iloc[-min(22,len(close))]) - 1) * 100 - (float(bench.iloc[-1]) / float(bench.iloc[-min(22,len(bench))]) - 1) * 100 if len(bench) >= 22 else np.nan
                            rel3_value = (last / float(close.iloc[-min(64,len(close))]) - 1) * 100 - (float(bench.iloc[-1]) / float(bench.iloc[-min(64,len(bench))]) - 1) * 100 if len(bench) >= 64 else np.nan
                            drill_rows.append({"Stock":symbol.replace(".NS",""),"Zone entry date":stock_zone_entry or "—","Days in current zone":stock_zone_days if stock_zone_days else "Insufficient history","Rotation zone":current_zone,"Zone change (5 sessions)":transition,"Latest close":last,"1D %":(last/prev-1)*100 if prev else np.nan,"1M %":(last/close.iloc[-min(22,len(close))]-1)*100,"3M %":(last/close.iloc[-min(64,len(close))]-1)*100,"1M vs NIFTY 50 (pp)":rel1_value,"3M vs NIFTY 50 (pp)":rel3_value,"Above 50 EMA":bool(last>e50) if pd.notna(e50) else "Insufficient history"})
                        if drill_rows:
                            drill_df = pd.DataFrame(drill_rows)
                            st.markdown("**Constituent stock rotation** · each stock is classified against NIFTY 50 using relative 1M and 3M performance.")
                            counts = drill_df["Rotation zone"].value_counts()
                            zone_cols = st.columns(4)
                            for zi, zone in enumerate(["Leading","Improving","Weakening","Lagging"]):
                                with zone_cols[zi]:
                                    st.metric(zone, int(counts.get(zone,0)))
                            st.dataframe(drill_df.sort_values(["Rotation zone","3M vs NIFTY 50 (pp)"],ascending=[True,False]),use_container_width=True,hide_index=True)
                            st.markdown("**Stocks changing rotation zone over the latest five available sessions**")
                            if stock_transition_rows:
                                st.dataframe(pd.DataFrame(stock_transition_rows),use_container_width=True,hide_index=True)
                            else:
                                st.info("No constituent stock zone changes detected over the latest five available sessions.")
                            st.markdown("**Strongest stocks in this micro sector**")
                            st.dataframe(drill_df.sort_values("3M vs NIFTY 50 (pp)",ascending=False).head(5)[["Stock","Rotation zone","1D %","1M %","3M %","1M vs NIFTY 50 (pp)","3M vs NIFTY 50 (pp)"]],use_container_width=True,hide_index=True)
                            st.code(" ".join(s.replace(".NS","") for s in chosen_symbols), language="text")
                            st.caption("Copy the displayed symbols into your TradingView watchlist. Stock rotation zones compare each constituent with NIFTY 50; this is a relative-strength classification, not an investment recommendation.")
                        else:
                            st.warning("No constituent prices were returned for this micro sector.")
                    else:
                        st.warning("No usable micro-sector prices were returned. Refresh later; no sample values are shown.")
            
            
            
    if dashboard_section == "HVQ Scanner":
        try:
            from institutional_volume_intelligence import render_institutional_volume_intelligence
            _ivi_config = fyers_credentials()
            _ivi_token = st.session_state.get("fyers_access_token")
            _ivi_app_id = _ivi_config[0] if _ivi_config else None
            render_institutional_volume_intelligence(_ivi_app_id, _ivi_token, MICRO_SECTORS)
        except Exception as ivi_error:
            st.error(f"HVQ Scanner failed: {type(ivi_error).__name__}: {ivi_error}")

            st.caption("The sector and microsector dashboard remains available. Share this exact error if it appears.")

    if dashboard_section == "1-Hour Strength Screener":
        st.header("1-Hour Strength Screener")
        try:
            from canonical_rotation_context import ensure_canonical_rotation_context
            _rotation_ready, _rotation_error = ensure_canonical_rotation_context(MICRO_SECTORS)
            if not _rotation_ready:
                st.warning(f"Canonical rotation context remains unavailable: {_rotation_error}")
        except Exception as _rotation_context_error:
            st.warning(f"Canonical rotation context could not be initialised: {type(_rotation_context_error).__name__}: {_rotation_context_error}")
        # Keep the existing screener renderer and its canonical sector/microsector inputs.
        import inspect
        _hourly_params = inspect.signature(render_hourly_strength_screener).parameters
        if len(_hourly_params) >= 2:
            render_hourly_strength_screener(SECTOR_TICKERS, MICRO_SECTORS)
        else:
            render_hourly_strength_screener()

    if dashboard_section == "Weakness & Breakdown Radar":
        st.header("Weakness & Breakdown Radar")
        try:
            from canonical_rotation_context import ensure_canonical_rotation_context
            _rotation_ready, _rotation_error = ensure_canonical_rotation_context(MICRO_SECTORS)
            if not _rotation_ready:
                st.warning(f"Canonical rotation context remains unavailable: {_rotation_error}")
        except Exception as _rotation_context_error:
            st.warning(f"Canonical rotation context could not be initialised: {type(_rotation_context_error).__name__}: {_rotation_context_error}")
        try:
            from weakness_breakdown_radar import render_weakness_breakdown_radar
            _weak_fyers_config = fyers_credentials()
            _weak_fyers_token = st.session_state.get("fyers_access_token")
            _weak_fyers_session = (_weak_fyers_config[0], _weak_fyers_token) if _weak_fyers_config and _weak_fyers_token else None
            render_weakness_breakdown_radar({}, {}, _weak_fyers_session, MICRO_SECTORS)
        except Exception as _weakness_error:
            st.error(f"Weakness & Breakdown Radar failed: {type(_weakness_error).__name__}: {_weakness_error}")


    if dashboard_section == "Fresh Breakdown":
        st.header("Fresh Breakdown")
        try:
            from canonical_rotation_context import ensure_canonical_rotation_context
            _rotation_ready, _rotation_error = ensure_canonical_rotation_context(MICRO_SECTORS)
            if not _rotation_ready:
                st.warning(f"Canonical rotation context remains unavailable: {_rotation_error}")
        except Exception as _rotation_context_error:
            st.warning(f"Canonical rotation context could not be initialised: {type(_rotation_context_error).__name__}: {_rotation_context_error}")
        try:
            from weakness_breakdown_radar import render_fresh_breakdown_scan
            _fresh_fyers_config = fyers_credentials()
            _fresh_fyers_token = st.session_state.get("fyers_access_token")
            _fresh_fyers_session = (_fresh_fyers_config[0], _fresh_fyers_token) if _fresh_fyers_config and _fresh_fyers_token else None
            render_fresh_breakdown_scan(_fresh_fyers_session)
        except Exception as _fresh_breakdown_error:
            st.error(f"Fresh Breakdown scanner failed: {type(_fresh_breakdown_error).__name__}: {_fresh_breakdown_error}")

    if dashboard_section == "Momentum Intelligence":
        try:
            if not st.session_state.get("master_sector_rotation_zones") or not st.session_state.get("master_microsector_rotation_zones"):
                from canonical_rotation_context import ensure_canonical_rotation_context
                _momentum_rotation_ready, _momentum_rotation_error = ensure_canonical_rotation_context(MICRO_SECTORS)
                if not _momentum_rotation_ready:
                    st.warning(f"Canonical rotation context remains unavailable: {_momentum_rotation_error}")
            from momentum_intelligence import render_momentum_intelligence
            render_momentum_intelligence(CANONICAL_MICROSECTOR_MASTER)
        except Exception as _momentum_error:
            st.error(f"Momentum Intelligence failed: {type(_momentum_error).__name__}: {_momentum_error}")
            st.caption("Existing canonical dashboard tabs remain unchanged. Share this exact error if it appears.")


if active_page == "Stock Selection Engine":
    st.title("Stock Selection Engine")
    st.caption("Canonical F&O universe only · 221 stocks · 11 sectors · 54 microsectors. Daily price triggers and weekly Stochastic MTM reversals are evaluated independently.")
    from canonical_stock_selection_engine import build_stock_selection_candidates, build_weekly_stochastic_mtm_candidates
    from canonical_rotation_context import ensure_canonical_rotation_context

    if CANONICAL_MICROSECTOR_MASTER is None or CANONICAL_MICROSECTOR_MASTER.empty:
        st.error("The canonical F&O master is unavailable. No stock universe has been substituted.")
    else:
        if st.button("↻ Refresh candidate data", key="refresh_canonical_stock_selection"):
            _canonical_selection_download.clear()
            st.cache_data.clear()
            st.rerun()

        @st.cache_data(ttl=900, show_spinner=False)
        def _canonical_selection_download(symbols):
            try:
                return yf.download(list(symbols), period="1y", interval="1d", group_by="ticker",
                                   auto_adjust=True, progress=False, threads=False)
            except Exception:
                return pd.DataFrame()

        _canonical_symbols = tuple(sorted(CANONICAL_MICROSECTOR_MASTER["Yahoo_Symbol"].astype(str).unique()))
        _canonical_selection_tickers = tuple(sorted(set(_canonical_symbols) | {"^NSEI"}))
        _canonical_now = pd.Timestamp.now(tz="Asia/Kolkata")
        _canonical_cutoff = _canonical_now.date() if _canonical_now.strftime("%H:%M") >= "15:35" else (_canonical_now.date() - pd.Timedelta(days=1))

        with st.spinner("Loading canonical F&O prices and the dashboard's sector/microsector rotation zones…"):
            _canonical_raw = _canonical_selection_download(_canonical_selection_tickers)
            _rotation_ready, _rotation_error = ensure_canonical_rotation_context(MICRO_SECTORS)

        if _canonical_raw.empty:
            st.error("Daily OHLCV download returned no usable data. No candidates have been generated.")
        elif not _rotation_ready:
            st.error("Canonical rotation inputs are unavailable: " + str(_rotation_error))
        else:
            def _canonical_selection_close(symbol):
                try:
                    if isinstance(_canonical_raw.columns, pd.MultiIndex):
                        if (symbol, "Close") in _canonical_raw.columns:
                            series = _canonical_raw[(symbol, "Close")]
                        elif ("Close", symbol) in _canonical_raw.columns:
                            series = _canonical_raw[("Close", symbol)]
                        else:
                            return pd.Series(dtype=float)
                    else:
                        return pd.Series(dtype=float)
                    series = pd.to_numeric(series, errors="coerce").dropna()
                    series.index = pd.to_datetime(series.index).tz_localize(None)
                    return series[~series.index.duplicated(keep="last")].sort_index()
                except Exception:
                    return pd.Series(dtype=float)

            _canonical_benchmark = _canonical_selection_close("^NSEI")
            _canonical_stock_rows = []
            _canonical_micro_map = {}
            for _master_row in CANONICAL_MICROSECTOR_MASTER.itertuples(index=False):
                _symbol = str(_master_row.Symbol)
                _ticker = str(_master_row.Yahoo_Symbol)
                _micro = str(_master_row.Microsector)
                _sector = str(_master_row.Sector)
                _close = _canonical_selection_close(_ticker)
                _aligned = pd.concat([_close.rename("stock"), _canonical_benchmark.rename("bench")], axis=1).dropna().sort_index()
                if len(_aligned) < 64:
                    continue
                _rel1 = (_aligned["stock"] / _aligned["stock"].shift(21) - 1) - (_aligned["bench"] / _aligned["bench"].shift(21) - 1)
                _rel3 = (_aligned["stock"] / _aligned["stock"].shift(63) - 1) - (_aligned["bench"] / _aligned["bench"].shift(63) - 1)
                _zone_values = pd.Series(
                    np.select(
                        [(_rel3 >= 0) & (_rel1 >= 0), (_rel3 >= 0) & (_rel1 < 0), (_rel3 < 0) & (_rel1 >= 0)],
                        ["Leading", "Weakening", "Improving"], default="Lagging"
                    ), index=_aligned.index, dtype="object"
                ).where(_rel1.notna() & _rel3.notna())
                _days, _entry = _zone_streak_details(_zone_values)
                _valid_zones = _zone_values.dropna()
                if _valid_zones.empty:
                    continue
                _canonical_stock_rows.append({
                    "Stock": _symbol, "Micro sector": _micro, "Group": _sector,
                    "Stock Rotation Zone": str(_valid_zones.iloc[-1]),
                    "Days in current zone": _days, "Zone entry date": _entry,
                })

            _canonical_sector_zones = st.session_state.get("master_sector_rotation_zones", {})
            _canonical_micro_zones = st.session_state.get("master_microsector_rotation_zones", {})
            _canonical_rotation_rows = [{"Sector": k, "Current zone": v} for k, v in _canonical_sector_zones.items()]
            _canonical_micro_df = pd.DataFrame([{"Micro sector": k, "Zone": v} for k, v in _canonical_micro_zones.items()])

            if not _canonical_rotation_rows or not _canonical_micro_zones:
                st.error("Sector or microsector rotation maps are incomplete. No candidates have been generated.")
            else:
                _canonical_buy, _canonical_sell, _canonical_daily_asof = build_stock_selection_candidates(
                    _canonical_raw, _canonical_stock_rows, _canonical_micro_df,
                    _canonical_rotation_rows, today=_canonical_now
                )
                _canonical_weekly_buy, _canonical_weekly_sell, _canonical_weekly_asof = build_weekly_stochastic_mtm_candidates(
                    _canonical_raw, _canonical_stock_rows, _canonical_micro_df,
                    _canonical_rotation_rows, today=_canonical_now
                )
                st.caption(f"Latest evaluated completed daily session: {_canonical_daily_asof or 'Unavailable'} · Rotation zones: Canonical dashboard model · Price cache: up to 15 minutes")
                _canonical_buy_tab, _canonical_sell_tab, _canonical_smi_tab = st.tabs([
                    f"Bullish Stocks · BUY ({len(_canonical_buy)})",
                    f"Bearish Stocks · SELL ({len(_canonical_sell)})",
                    "Weekly Stochastic MTM"
                ])
                with _canonical_buy_tab:
                    if not _canonical_buy.empty:
                        _cols = [c for c in ["Stock", "Signal date", "Close", "Breakout level", "Volume classification", "Volume / 20D average", "EMA status", "Sector", "Sector zone", "Microsector", "Microsector zone", "Stock zone", "Stock zone age (sessions)", "Stock zone entry date"] if c in _canonical_buy.columns]
                        st.dataframe(_style_rotation_table(_canonical_buy[_cols], zone_columns=("Sector zone", "Microsector zone", "Stock zone")), use_container_width=True, hide_index=True)
                        st.download_button("Download BUY candidates CSV", _canonical_buy[_cols].to_csv(index=False).encode("utf-8-sig"), file_name="canonical_bullish_buy_candidates.csv", mime="text/csv", key="canonical_selection_buy_csv")
                    else:
                        st.info("No bullish stocks currently meet every daily Stock Selection Engine condition.")
                with _canonical_sell_tab:
                    if not _canonical_sell.empty:
                        _cols = [c for c in ["Stock", "Signal date", "Close", "Volume classification", "Volume / 20D average", "EMA status", "Sector", "Sector zone", "Microsector", "Microsector zone", "Stock zone", "Stock zone age (sessions)", "Stock zone entry date"] if c in _canonical_sell.columns]
                        st.dataframe(_style_rotation_table(_canonical_sell[_cols], zone_columns=("Sector zone", "Microsector zone", "Stock zone")), use_container_width=True, hide_index=True)
                        st.download_button("Download SELL candidates CSV", _canonical_sell[_cols].to_csv(index=False).encode("utf-8-sig"), file_name="canonical_bearish_sell_candidates.csv", mime="text/csv", key="canonical_selection_sell_csv")
                    else:
                        st.info("No bearish stocks currently meet every daily Stock Selection Engine condition.")
                with _canonical_smi_tab:
                    st.subheader("Weekly Stochastic MTM Reversal")
                    st.caption("Completed weekly candles only · K 15 / smoothing 5 / double smoothing 5 / D EMA 15. Bullish: K and D below -30 with K crossing above D; sector and microsector Leading/Improving. Bearish: K and D above +30 with K crossing below D; sector and microsector Weakening/Lagging.")
                    st.caption(f"Latest completed weekly candle: {_canonical_weekly_asof or 'Unavailable'}")
                    _smi_bull_tab, _smi_bear_tab = st.tabs([
                        f"Bullish Reversal ({len(_canonical_weekly_buy)})",
                        f"Bearish Reversal ({len(_canonical_weekly_sell)})"
                    ])
                    with _smi_bull_tab:
                        if not _canonical_weekly_buy.empty:
                            st.dataframe(_style_rotation_table(_canonical_weekly_buy, zone_columns=("Sector zone", "Microsector zone")), use_container_width=True, hide_index=True)
                            st.download_button("Download weekly bullish reversals CSV", _canonical_weekly_buy.to_csv(index=False).encode("utf-8-sig"), file_name="canonical_weekly_stochastic_bullish_reversals.csv", mime="text/csv", key="canonical_weekly_smi_bull")
                        else:
                            st.info("No stocks currently meet all weekly bullish Stochastic MTM reversal conditions.")
                    with _smi_bear_tab:
                        if not _canonical_weekly_sell.empty:
                            st.dataframe(_style_rotation_table(_canonical_weekly_sell, zone_columns=("Sector zone", "Microsector zone")), use_container_width=True, hide_index=True)
                            st.download_button("Download weekly bearish reversals CSV", _canonical_weekly_sell.to_csv(index=False).encode("utf-8-sig"), file_name="canonical_weekly_stochastic_bearish_reversals.csv", mime="text/csv", key="canonical_weekly_smi_bear")
                        else:
                            st.info("No stocks currently meet all weekly bearish Stochastic MTM reversal conditions.")

if active_page == "Breakout Scanners":
    from explosive_breakout_scanner import render_explosive_breakout_scanner

    with st.expander("🚀 Explosive Breakout Scanner", expanded=False):
        render_explosive_breakout_scanner()

    from historical_breakout_postmortem import render_historical_breakout_postmortem

    with st.expander("🔬 Historical Explosive Winners & Pre-Breakout Signature", expanded=False):
        render_historical_breakout_postmortem()

if active_page == "Stage 2 B1 Fundamentals":
    from b1_fundamental_screener import render_b1_fundamentals_tab

    b1_fundamental_tabs = st.tabs(["Smallcap & Midcap Stage 2 B1 Fundamentals"])
    with b1_fundamental_tabs[0]:
        render_b1_fundamentals_tab()


if active_page == "Sector Leadership & Heatmap":
    # Leading sectors: rank recent 1-week performance against NIFTY 50, independent of sidebar lookback.
    st.markdown("""<div style="font-size:clamp(26px,3.5vw,38px);font-weight:850;letter-spacing:-1px;line-height:1.15;margin:10px 0 8px;background:linear-gradient(90deg,#19e6a0,#29c7d6,#4aa8ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Leading sectors</div>""", unsafe_allow_html=True)
    # Explanatory caption removed to save vertical space.
    # Representative liquid stocks by sector; rank only when source history is available.
    SECTOR_LEADING_STOCKS = {
        str(sector): [
            (str(row.Company), str(row.Yahoo_Symbol))
            for row in group.sort_values("Company").head(6).itertuples(index=False)
        ]
        for sector, group in CANONICAL_MICROSECTOR_MASTER.groupby("Sector", sort=True)
    }

    if st.button("Load / refresh leading-sector rankings", key="load_leading_sector_rankings"):
        get_history.clear()
        st.session_state["load_leading_sector_rankings_loaded"] = True
    if st.session_state.get("load_leading_sector_rankings_loaded", False):
            leading_sector_rows = []
            rotation_zone_rows = []
            with st.spinner("Checking multi-timeframe sector strength…"):
                weekly_nifty_df, weekly_nifty_err = get_history("^NSEI", "3mo", "1d")
                weekly_nifty_close = weekly_nifty_df["Close"].dropna() if not weekly_nifty_df.empty else pd.Series(dtype=float)
                if len(weekly_nifty_close) >= 6:
                    nifty_week_return = (float(weekly_nifty_close.iloc[-1]) / float(weekly_nifty_close.iloc[-6]) - 1) * 100
                    nifty_month_return = (float(weekly_nifty_close.iloc[-1]) / float(weekly_nifty_close.iloc[-22]) - 1) * 100 if len(weekly_nifty_close) >= 22 else np.nan
                    nifty_3m_return = (float(weekly_nifty_close.iloc[-1]) / float(weekly_nifty_close.iloc[-63]) - 1) * 100 if len(weekly_nifty_close) >= 63 else np.nan
                    for sector, member_tickers in SECTOR_STOCKS.items():
                        _member_series = []
                        for _ticker in member_tickers:
                            _member_df, _member_error = get_history(_ticker, "3mo", "1d")
                            if _member_df.empty or not {"Date", "Close"}.issubset(_member_df.columns):
                                continue
                            _member_close = _member_df.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last").set_index("Date")["Close"]
                            _member_close = pd.to_numeric(_member_close, errors="coerce").dropna()
                            if len(_member_close) >= 6:
                                _member_series.append(_member_close.rename(_ticker))
                        if not _member_series:
                            continue
                        _member_prices = pd.concat(_member_series, axis=1).sort_index()
                        _normalised_members = _member_prices.apply(lambda _s: _s / _s.dropna().iloc[0] * 100 if _s.notna().any() else _s)
                        sector_close = _normalised_members.mean(axis=1).dropna()
                        if len(sector_close) >= 6 and len(weekly_nifty_close) >= 6:
                            sector_week_return = (float(sector_close.iloc[-1]) / float(sector_close.iloc[-6]) - 1) * 100
                            sector_month_return = (float(sector_close.iloc[-1]) / float(sector_close.iloc[-22]) - 1) * 100 if len(sector_close) >= 22 else np.nan
                            sector_3m_return = (float(sector_close.iloc[-1]) / float(sector_close.iloc[-63]) - 1) * 100 if len(sector_close) >= 63 else np.nan
                            relative_week = sector_week_return - nifty_week_return
                            relative_month = sector_month_return - nifty_month_return if pd.notna(sector_month_return) and pd.notna(nifty_month_return) else np.nan
                            relative_3m = sector_3m_return - nifty_3m_return if pd.notna(sector_3m_return) and pd.notna(nifty_3m_return) else np.nan
                            # Match the authoritative F&O basket sector-rotation engine:
                            # relative ratio versus its 20-session mean + 5-session RS momentum.
                            aligned_sector = pd.concat(
                                [sector_close.rename("sector"), weekly_nifty_close.rename("nifty")],
                                axis=1,
                            ).dropna()
                            relative_series = (aligned_sector["sector"] / aligned_sector["nifty"]) * 100
                            relative_mean = relative_series.rolling(20, min_periods=8).mean()
                            relative_momentum = relative_series.pct_change(5) * 100

                            def _rotation_zone_at(position):
                                if position < 0 or position >= len(relative_series):
                                    return "Insufficient data"
                                if pd.isna(relative_mean.iloc[position]) or pd.isna(relative_momentum.iloc[position]):
                                    return "Insufficient data"
                                strong = relative_series.iloc[position] >= relative_mean.iloc[position]
                                accelerating = relative_momentum.iloc[position] >= 0
                                if strong and accelerating:
                                    return "Leading"
                                if strong:
                                    return "Weakening"
                                if accelerating:
                                    return "Improving"
                                return "Lagging"

                            # Prefer the Main Dashboard's shared authoritative snapshot.
                            # The local calculation is the same formula and is only a fallback
                            # when this tab is opened before Main Dashboard has been loaded.
                            _shared_sector_zones = st.session_state.get("master_sector_rotation_zones", {})
                            current_zone = _shared_sector_zones.get(sector, "Not separately indexed")
                            previous_zone = _rotation_zone_at(max(0, len(relative_series) - 6))
                            rotation_zone_rows.append({"Sector": sector, "Previous zone": previous_zone, "Current zone": current_zone})
                            score_parts = [(relative_week, 0.30), (relative_month, 0.40), (relative_3m, 0.30)]
                            valid_parts = [(value, weight) for value, weight in score_parts if pd.notna(value)]
                            leadership_score = sum(value * weight for value, weight in valid_parts) / sum(weight for _, weight in valid_parts) if valid_parts else np.nan
                            if pd.notna(leadership_score):
                                leading_sector_rows.append({
                                    "Sector": sector,
                                    "Sector 1W (%)": sector_week_return,
                                    "NIFTY 1W (%)": nifty_week_return,
                                    "1W outperformance (pp)": relative_week,
                                    "1M outperformance (pp)": relative_month,
                                    "3M outperformance (pp)": relative_3m,
                                    "Multi-timeframe score (pp)": leadership_score,
                                })
            if leading_sector_rows:
                leading_df = pd.DataFrame(leading_sector_rows)
                ranked_sectors = leading_df.sort_values("Multi-timeframe score (pp)", ascending=False).copy()
                # Always show the four strongest sectors, even if fewer than four have a positive composite score.
                leaders = ranked_sectors.head(4).copy()
                current_top_names = leaders["Sector"].tolist()
            
                st.markdown("### Rotation signals · zone changes this week")
                st.caption("Zones use 1-month relative performance vs NIFTY 50 and short-term momentum (1-week relative performance minus 1-month relative performance). Weekly change compares with the close five sessions earlier.")
                zone_colors = {"Leading": "#169b62", "Improving": "#316ac5", "Weakening": "#c58a18", "Lagging": "#cf4b55", "Insufficient data": "#64748b"}
                zone_transition_rows = [row for row in rotation_zone_rows if row["Previous zone"] != row["Current zone"] and row["Previous zone"] != "Insufficient data" and row["Current zone"] != "Insufficient data"]
                if zone_transition_rows:
                    for row in zone_transition_rows:
                        color = zone_colors.get(row["Current zone"], "#64748b")
                        label = html.escape(row["Sector"])
                        transition = html.escape(row["Previous zone"] + " → " + row["Current zone"])
                        st.markdown(
                            f'<div style="display:inline-flex;align-items:center;gap:10px;flex-wrap:wrap;border:1px solid {color}88;border-radius:40px;padding:8px 16px;margin:4px 6px 4px 0;background:rgba(100,116,139,.05);font-size:16px;"><span style="font-weight:750;color:#e5e7eb;">{label}</span><span style="font-weight:750;color:{color};">{transition}</span></div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("No verified sector-zone changes detected versus five sessions ago, or insufficient historical data.")
                with st.expander("View all current sector zones", expanded=False):
                    zone_table = pd.DataFrame(rotation_zone_rows)
                    if not zone_table.empty:
                        st.dataframe(zone_table.rename(columns={"Previous zone": "Zone 5 sessions ago"}), use_container_width=True, hide_index=True)
            
                # Detect a genuine transition from relative underperformance (<= 0 pp)
                # to outperformance (> 0 pp), using the prior successful dashboard run.
                current_relative = {
                    str(row["Sector"]): float(row["1W outperformance (pp)"])
                    for _, row in ranked_sectors.iterrows()
                    if pd.notna(row["1W outperformance (pp)"])
                }
                previous_relative = st.session_state.get("previous_sector_relative_performance")
                if previous_relative is not None:
                    # Alert only for a genuinely fresh leader: it was underperforming,
                    # has now crossed above NIFTY 50, and has entered the current top-three list.
                    newly_outperforming = [
                        name for name, value in current_relative.items()
                        if value > 0
                        and name in previous_relative
                        and previous_relative[name] <= 0
                        and name in current_top_names
                    ]
                    if newly_outperforming:
                        alert_text = "🟨 SECTOR ROTATION ALERT · Now outperforming NIFTY 50: " + ", ".join(newly_outperforming)
                        st.toast(alert_text, icon="🟨")
                        st.markdown(
                            f'<div style="background:#fef3c7;color:#78350f;border:1px solid #f59e0b;'
                            f'border-left:6px solid #eab308;border-radius:10px;padding:12px 16px;'
                            f'font-weight:750;margin:8px 0 12px;">{html.escape(alert_text)}</div>',
                            unsafe_allow_html=True,
                        )
                st.session_state["previous_sector_relative_performance"] = current_relative
            
                # Newly entered sectors are highlighted yellow for this dashboard session.
                newly_entered_sectors = []
                previous_top_names = st.session_state.get("previous_top_4_sectors")
                if previous_top_names is not None:
                    newly_entered_sectors = [name for name in current_top_names if name not in previous_top_names]
                    exited = [name for name in previous_top_names if name not in current_top_names]
                    if newly_entered_sectors or exited:
                        alert_parts = []
                        if newly_entered_sectors:
                            alert_parts.append("New sector(s) entering top 4: " + ", ".join(newly_entered_sectors))
                        if exited:
                            alert_parts.append("Sector(s) leaving top 4: " + ", ".join(exited))
                        if newly_entered_sectors:
                            st.markdown(
                                '<div style="background:rgba(234,179,8,.12);color:#fde68a;border:1px solid #eab308;'
                                'border-left:5px solid #eab308;border-radius:10px;padding:10px 14px;'
                                'font-weight:750;margin:8px 0 12px;">🟨 SECTOR ROTATION · ' + html.escape(" · ".join(alert_parts)) + '</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.warning("🔔 Sector leadership changed · " + " · ".join(alert_parts))
                st.session_state["previous_top_4_sectors"] = current_top_names
                if leaders.empty:
                    st.info("Sector strength data is currently unavailable.")
                else:
                    leader_cols = st.columns(len(leaders))
                    for leader_col, (_, leader) in zip(leader_cols, leaders.iterrows()):
                        month_confirmation = f'{leader["1M outperformance (pp)"]:+.2f} pp' if pd.notna(leader["1M outperformance (pp)"]) else "N/A"
                        three_month_confirmation = f'{leader["3M outperformance (pp)"]:+.2f} pp' if pd.notna(leader["3M outperformance (pp)"]) else "N/A"
                        is_new_sector = leader["Sector"] in newly_entered_sectors
                        card_border = "#eab308" if is_new_sector else "#166534"
                        card_accent = "#eab308" if is_new_sector else "#22c55e"
                        card_bg = "rgba(234,179,8,0.10)" if is_new_sector else "rgba(34,197,94,0.08)"
                        card_title = "#fde68a" if is_new_sector else "#86efac"
                        card_text = "#fef3c7" if is_new_sector else "#a7f3d0"
                        leader_col.markdown(
                            f'<div style="border:1px solid {card_border};border-left:4px solid {card_accent};border-radius:10px;padding:9px 10px;min-height:100px;background:{card_bg};">'
                            f'<div style="font-size:12px;color:{card_title};margin-bottom:4px;">{"🟨 NEW · " if is_new_sector else ""}{leader["Sector"]}</div>'
                            f'<div style="font-size:clamp(17px,2vw,22px);font-weight:700;color:{card_accent};">{leader["Multi-timeframe score (pp)"]:+.2f} pp</div>'
                            f'<div style="font-size:10px;color:{card_text};">1W: {leader["Sector 1W (%)"]:+.2f}% · NIFTY {leader["NIFTY 1W (%)"]:+.2f}%</div>'
                            f'<div style="font-size:10px;color:{card_text};">vs NIFTY: 1W {leader["1W outperformance (pp)"]:+.2f} · 1M {month_confirmation} · 3M {three_month_confirmation}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        stock_universe = SECTOR_LEADING_STOCKS.get(leader["Sector"], [])
                        stock_leaders = []
                        with st.spinner(f'Ranking {leader["Sector"]} stocks…'):
                            for stock_name, stock_ticker in stock_universe:
                                stock_df, stock_err = get_history(stock_ticker, "3mo", "1d")
                                if stock_df.empty:
                                    continue
                                stock_close = pd.to_numeric(stock_df["Close"], errors="coerce").dropna()
                                if len(stock_close) >= 6 and stock_close.iloc[-6] != 0:
                                    stock_return = (float(stock_close.iloc[-1]) / float(stock_close.iloc[-6]) - 1) * 100
                                    stock_leaders.append({"Stock": stock_name, "Ticker": stock_ticker, "1W return (%)": stock_return})
                        leader_col.markdown("**Top 5 stocks · latest 5 sessions**")
                        if stock_leaders:
                            stock_leaders = sorted(stock_leaders, key=lambda row: row["1W return (%)"], reverse=True)[:5]
                            for rank, stock in enumerate(stock_leaders, start=1):
                                stock_color = "#22c55e" if stock["1W return (%)"] >= 0 else "#ef4444"
                                leader_col.markdown(
                                    f'<div style="display:flex;justify-content:space-between;gap:8px;padding:6px 0;border-bottom:1px solid #343a46;">'
                                    f'<span style="font-size:13px;color:#d1d5db;">{rank}. {stock["Stock"]}</span>'
                                    f'<span style="font-size:13px;font-weight:700;color:{stock_color};">{stock["1W return (%)"]:+.2f}%</span></div>',
                                    unsafe_allow_html=True,
                                )
                        else:
                            leader_col.caption("Stock-level data unavailable; no ranking shown.")
            else:
                st.info("Weekly sector momentum is temporarily unavailable because usable 3-month daily history was not returned.")
            
    with st.expander("Breadth Intelligence · NIFTY 50, sectors & micro-sectors", expanded=False):
        st.markdown("### Breadth Intelligence")
        st.caption("Measures participation separately from relative performance. Uses the official NIFTY 50 constituent list and adjusted daily prices. Percentages are equal-weighted; missing histories are excluded rather than treated as weak.")
        @st.cache_data(ttl=900, show_spinner=False)
        def _breadth_intelligence_frame():
            universe = nse500_data._constituents()
            tickers = tuple(universe["Ticker"].astype(str).tolist())
            closes, highs, _, _ = nse500_data._daily_ohlc(tickers)
            if closes is None or closes.empty:
                return pd.DataFrame(), "NIFTY 50 daily price history is unavailable."
            closes = closes.apply(pd.to_numeric, errors="coerce").sort_index()
            daily_returns = closes.pct_change(fill_method=None)
            benchmark_returns = daily_returns.mean(axis=1, skipna=True).fillna(0.0)
            benchmark = (1.0 + benchmark_returns).cumprod() * 100.0
            benchmark = benchmark.dropna()
            if benchmark.empty:
                return pd.DataFrame(), "A usable equal-weight NIFTY 50 benchmark could not be calculated."
            records = []
            for _, item in universe.iterrows():
                ticker = item["Ticker"]
                if ticker not in closes.columns:
                    continue
                series = closes[ticker].dropna()
                if len(series) < 205:
                    continue
                latest = float(series.iloc[-1])
                ema_values = {period: series.ewm(span=period, adjust=False, min_periods=period).mean() for period in (20, 50, 100, 200)}
                row = {
                    "Symbol": item["Symbol"], "Company": item["Company"],
                    "Sector": item["Sector"], "Industry": item.get("Industry", item["Sector"]),
                    "Latest close": latest, "Price date": pd.Timestamp(series.index[-1]).strftime("%d %b %Y"),
                }
                for period, ema in ema_values.items():
                    row[f"Above {period} EMA"] = bool(latest > float(ema.iloc[-1])) if pd.notna(ema.iloc[-1]) else np.nan
                row["Positive 1W"] = bool(latest > float(series.iloc[-6])) if len(series) >= 6 else np.nan
                row["Negative 1W"] = bool(latest < float(series.iloc[-6])) if len(series) >= 6 else np.nan
                row["Positive 1M"] = bool(latest > float(series.iloc[-22])) if len(series) >= 22 else np.nan
                row["Return 1M %"] = (latest / float(series.iloc[-22]) - 1) * 100 if len(series) >= 22 and float(series.iloc[-22]) else np.nan
                aligned = pd.concat([series.rename("stock"), benchmark.rename("benchmark")], axis=1).dropna()
                if len(aligned) >= 22:
                    stock_return = (float(aligned["stock"].iloc[-1]) / float(aligned["stock"].iloc[-22]) - 1) * 100
                    benchmark_return = (float(aligned["benchmark"].iloc[-1]) / float(aligned["benchmark"].iloc[-22]) - 1) * 100
                    row["1M vs NIFTY 50 (pp)"] = stock_return - benchmark_return
                    row["Outperforming NIFTY 50"] = stock_return > benchmark_return
                else:
                    row["1M vs NIFTY 50 (pp)"] = np.nan
                    row["Outperforming NIFTY 50"] = np.nan
                prior_20_close_high = series.iloc[-21:-1].max() if len(series) >= 21 else np.nan
                row["Fresh 20D closing high"] = bool(latest >= float(prior_20_close_high)) if pd.notna(prior_20_close_high) else np.nan
                recent_high = highs[ticker].dropna().tail(20).max() if highs is not None and not highs.empty and ticker in highs.columns else np.nan
                row["Near 20D high"] = bool(latest >= float(recent_high) * 0.995) if pd.notna(recent_high) and recent_high else np.nan
                records.append(row)
            return pd.DataFrame(records), None
        with st.spinner("Calculating NIFTY 50 breadth from constituent histories…"):
            breadth_universe, breadth_error = _breadth_intelligence_frame()
        if breadth_error:
            st.warning(breadth_error)
        elif breadth_universe.empty:
            st.info("No constituents had sufficient history for a reliable breadth calculation.")
        else:
            def _breadth_summary(frame, label):
                if frame.empty:
                    return None
                out = {"Name": label, "Stocks measured": len(frame)}
                fields = {
                    "Above 20 EMA %": "Above 20 EMA", "Above 50 EMA %": "Above 50 EMA",
                    "Above 100 EMA %": "Above 100 EMA", "Above 200 EMA %": "Above 200 EMA",
                    "Positive 1W %": "Positive 1W", "Positive 1M %": "Positive 1M",
                    "Outperforming NIFTY 50 %": "Outperforming NIFTY 50",
                    "Fresh 20D closing highs %": "Fresh 20D closing high",
                    "Near 20D high %": "Near 20D high",
                }
                for output, source in fields.items():
                    values = frame[source].dropna()
                    out[output] = float(values.astype(float).mean() * 100) if len(values) else np.nan
                out["Advances 1W"] = int(frame["Positive 1W"].fillna(False).sum())
                out["Declines 1W"] = int(frame["Negative 1W"].fillna(False).sum())
                out["Advance / Decline ratio 1W"] = out["Advances 1W"] / out["Declines 1W"] if out["Declines 1W"] else np.inf if out["Advances 1W"] else np.nan
                out["Average 1M relative return (pp)"] = pd.to_numeric(frame["1M vs NIFTY 50 (pp)"], errors="coerce").mean()
                out["Breadth vs RS quadrant"] = (
                    "Broad leadership" if pd.notna(out["Above 50 EMA %"]) and out["Above 50 EMA %"] >= 60 and pd.notna(out["Outperforming NIFTY 50 %"]) and out["Outperforming NIFTY 50 %"] >= 50
                    else "Participation, weak RS" if pd.notna(out["Above 50 EMA %"]) and out["Above 50 EMA %"] >= 60
                    else "Narrow leadership" if pd.notna(out["Outperforming NIFTY 50 %"]) and out["Outperforming NIFTY 50 %"] >= 50
                    else "Weak participation"
                )
                return out
            overall = _breadth_summary(breadth_universe, "NIFTY 50")
            metric_cols = st.columns(4)
            for col, key, label in zip(metric_cols, ["Above 20 EMA %", "Above 50 EMA %", "Above 100 EMA %", "Above 200 EMA %"], ["Above 20 EMA", "Above 50 EMA", "Above 100 EMA", "Above 200 EMA"]):
                value = overall.get(key, np.nan)
                col.metric(label, f"{value:.1f}%" if pd.notna(value) else "—", f"{overall['Stocks measured']} stocks")
            st.caption(f"Equal-weighted NIFTY 50 breadth · {breadth_universe['Price date'].mode().iloc[0]} · {overall['Outperforming NIFTY 50 %']:.1f}% outperforming the equal-weight benchmark over 1 month · {overall['Near 20D high %']:.1f}% near 20-day highs.")
            st.markdown("**NIFTY 50 participation and leadership snapshot**")
            overall_view = pd.DataFrame([overall]).drop(columns=["Name"])
            st.dataframe(overall_view, use_container_width=True, hide_index=True)
            def _group_breadth(frame, group_col):
                rows = []
                for group_name, group_frame in frame.groupby(group_col, dropna=False):
                    if str(group_name).strip().lower() in ("", "nan", "none"):
                        continue
                    summary = _breadth_summary(group_frame, str(group_name))
                    if summary and summary["Stocks measured"] >= 3:
                        rows.append(summary)
                return pd.DataFrame(rows)
            sector_breadth = _group_breadth(breadth_universe, "Sector")
            industry_breadth = _group_breadth(breadth_universe, "Industry")
            st.markdown("**Sector breadth vs relative strength**")
            if not sector_breadth.empty:
                sector_breadth = sector_breadth.sort_values(["Above 50 EMA %", "Outperforming NIFTY 50 %"], ascending=False, na_position="last")
                st.dataframe(sector_breadth, use_container_width=True, hide_index=True)
                sector_scatter = px.scatter(sector_breadth, x="Above 50 EMA %", y="Outperforming NIFTY 50 %", size="Stocks measured", color="Breadth vs RS quadrant", hover_name="Name", hover_data=["Average 1M relative return (pp)", "Above 200 EMA %"], title="Sector breadth vs relative strength · high breadth does not automatically mean leadership", template="plotly_white")
                sector_scatter.add_vline(x=60, line_dash="dash", line_color="#64748b")
                sector_scatter.add_hline(y=50, line_dash="dash", line_color="#64748b")
                sector_scatter.update_layout(height=470, xaxis_title="Constituents above 50 EMA (%)", yaxis_title="Constituents outperforming NIFTY 50 over 1M (%)")
                st.plotly_chart(sector_scatter, use_container_width=True, config={"displaylogo": False}, key="breadth_sector_rs_quadrant")
            st.markdown("**Micro-sector breadth vs relative strength**")
            micro_breadth_rows = []
            for micro_name, (micro_group, symbols) in MICRO_SECTORS.items():
                selected = breadth_universe[breadth_universe["Symbol"].isin([symbol.replace(".NS", "") for symbol in symbols])]
                summary = _breadth_summary(selected, micro_name)
                if summary and summary["Stocks measured"] >= 3:
                    summary["Group"] = micro_group
                    micro_breadth_rows.append(summary)
            micro_breadth_intel = pd.DataFrame(micro_breadth_rows)
            if not micro_breadth_intel.empty:
                micro_breadth_intel = micro_breadth_intel.sort_values(["Above 50 EMA %", "Outperforming NIFTY 50 %"], ascending=False, na_position="last")
                st.dataframe(micro_breadth_intel, use_container_width=True, hide_index=True)
                micro_scatter = px.scatter(micro_breadth_intel, x="Above 50 EMA %", y="Outperforming NIFTY 50 %", size="Stocks measured", color="Breadth vs RS quadrant", hover_name="Name", hover_data=["Group", "Average 1M relative return (pp)", "Above 200 EMA %"], title="Micro-sector breadth vs relative strength", template="plotly_white")
                micro_scatter.add_vline(x=60, line_dash="dash", line_color="#64748b")
                micro_scatter.add_hline(y=50, line_dash="dash", line_color="#64748b")
                micro_scatter.update_layout(height=520, xaxis_title="Constituents above 50 EMA (%)", yaxis_title="Constituents outperforming NIFTY 50 over 1M (%)")
                st.plotly_chart(micro_scatter, use_container_width=True, config={"displaylogo": False}, key="breadth_micro_rs_quadrant")
            else:
                st.info("No micro-sector baskets currently have at least three NIFTY 50 constituents with sufficient history.")
            st.markdown("**Industry drill-down**")
            if not industry_breadth.empty:
                industry_options = sorted(industry_breadth["Name"].astype(str).tolist())
                selected_industry = st.selectbox("Choose an industry", industry_options, key="breadth_industry_drilldown")
                industry_stocks = breadth_universe[breadth_universe["Industry"].astype(str) == selected_industry].copy()
                industry_stocks = industry_stocks.sort_values("1M vs NIFTY 50 (pp)", ascending=False, na_position="last")
                st.dataframe(industry_stocks[["Symbol", "Company", "Latest close", "Above 20 EMA", "Above 50 EMA", "Above 100 EMA", "Above 200 EMA", "1M vs NIFTY 50 (pp)", "Near 20D high"]], use_container_width=True, hide_index=True)
            st.download_button("Download NIFTY 50 breadth CSV", breadth_universe.to_csv(index=False).encode("utf-8-sig"), file_name="nifty500_breadth_intelligence.csv", mime="text/csv", key="download_nifty500_breadth_intelligence")

    st.markdown("""<div style="font-size:clamp(26px,3.5vw,38px);font-weight:850;letter-spacing:-1px;line-height:1.15;margin:10px 0 8px;background:linear-gradient(90deg,#60a5fa,#a78bfa,#f472b6);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">NIFTY 50 stock heatmap</div>""", unsafe_allow_html=True)
    st.caption("NIFTY 50 constituents only · Tile size is equal-weighted in this view · Green = positive daily change, red = negative daily change")
    NIFTY50_HEATMAP_SYMBOLS = [
        "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
        "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS", "BHARTIARTL.NS",
        "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS", "EICHERMOT.NS", "ETERNAL.NS",
        "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HINDALCO.NS",
        "HINDUNILVR.NS", "ICICIBANK.NS", "INDUSINDBK.NS", "INFY.NS", "ITC.NS",
        "JIOFIN.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS", "M&M.NS",
        "MARUTI.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS", "POWERGRID.NS",
        "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS", "SHRIRAMFIN.NS", "SUNPHARMA.NS",
        "TATACONSUM.NS", "TATAMOTORS.NS", "TATASTEEL.NS", "TCS.NS", "TECHM.NS",
        "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "WIPRO.NS", "TMPV.NS"
    ]
    @st.cache_data(ttl=300, show_spinner=False)
    def _nifty50_heatmap_data(symbols: tuple[str, ...]):
        raw = yf.download(list(symbols), period="5d", interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=False)
        rows = []
        for symbol in symbols:
            try:
                frame = raw[symbol].dropna(subset=["Close"])
                closes = frame["Close"].dropna()
                if len(closes) >= 2 and float(closes.iloc[-2]) != 0:
                    last_close = float(closes.iloc[-1])
                    change_pct = (last_close / float(closes.iloc[-2]) - 1) * 100
                    rows.append({"Symbol": symbol.removesuffix(".NS"), "Close": last_close, "Change (%)": change_pct})
            except (KeyError, TypeError, ValueError, IndexError):
                continue
        return pd.DataFrame(rows)
    if st.button("Load / refresh NIFTY 50 heatmap", key="load_nifty50_heatmap"):
        _nifty50_heatmap_data.clear()
        st.session_state["nifty50_heatmap_loaded"] = True
    if st.session_state.get("nifty50_heatmap_loaded", False):
        with st.spinner("Loading NIFTY 50 constituent performance…"):
            heatmap_df = _nifty50_heatmap_data(tuple(NIFTY50_HEATMAP_SYMBOLS))
        if heatmap_df.empty:
            st.warning("NIFTY 50 heatmap data is temporarily unavailable from the public data source.")
        else:
            # Drop invalid percentage rows before plotting; NaN labels usually indicate an invalid
            # text-template field or a source row without a valid close.
            heatmap_df["Change (%)"] = pd.to_numeric(heatmap_df["Change (%)"], errors="coerce")
            heatmap_df = heatmap_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Change (%)", "Close"])
            heatmap_df["Direction"] = np.where(heatmap_df["Change (%)"] >= 0, "Positive", "Negative")
            heatmap_df["Display change"] = heatmap_df["Change (%)"].map(lambda value: f"{value:+.2f}%")
            heatmap_fig = px.treemap(
                heatmap_df, path=["Direction", "Symbol"], values=np.ones(len(heatmap_df)),
                color="Change (%)", color_continuous_scale=["#ef4444", "#252a34", "#16a34a"],
                color_continuous_midpoint=0,
                custom_data=["Display change", "Close"],
                hover_data={"Close": ":,.2f", "Change (%)": ":.2f", "Direction": False, "Display change": False}
            )
            # Use explicit customdata for the percentage text; %{color} is not a reliable
            # numeric placeholder in Plotly treemap text templates.
            heatmap_fig.update_traces(
                texttemplate="%{label}<br>%{customdata[0]}",
                textfont_size=12,
                hovertemplate="<b>%{label}</b><br>Daily change: %{customdata[0]}<br>Close: ₹%{customdata[1]:,.2f}<extra></extra>",
            )
            heatmap_fig.update_layout(template="plotly_dark", height=520, margin=dict(l=4, r=4, t=8, b=4), coloraxis_colorbar_title="Daily %")
            st.plotly_chart(heatmap_fig, use_container_width=True, config={"displaylogo": False}, key="nifty50_only_treemap")
    st.divider()

if active_page == "Historical Returns":
    tabs = [st.expander("NIFTY historical returns", expanded=False)]
    with tabs[0]:
        st.markdown("""<div style="font-size:clamp(24px,3vw,34px);font-weight:850;background:linear-gradient(90deg,#f59e0b,#f97316);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">NIFTY historical returns</div>""", unsafe_allow_html=True)
        st.caption("Calendar-year returns and monthly return heatmap, calculated from returned daily NIFTY 50 closing prices. Historical performance is not a prediction.")
        @st.cache_data(ttl=3600, show_spinner=False)
        def _nifty_long_history(ticker: str):
            return get_history(ticker, "10y", "1d")
        if st.button("Load / refresh NIFTY historical returns", key="load_nifty_historical_returns"):
            _nifty_long_history.clear()
            get_history.clear()
            st.session_state["nifty_historical_returns_loaded"] = True
        if st.session_state.get("nifty_historical_returns_loaded", False):
            with st.spinner("Loading up to 10 years of NIFTY 50 daily history…"):
                nifty_long, nifty_long_error = _nifty_long_history(INDEXES["NIFTY 50"])
            if nifty_long.empty or "Close" not in nifty_long.columns:
                st.warning(f"Long-history data unavailable: {nifty_long_error or 'No usable NIFTY 50 daily closes returned.'}")
            else:
                hist = nifty_long.copy()
                hist["Date"] = pd.to_datetime(hist["Date"], errors="coerce")
                hist = hist.dropna(subset=["Date", "Close"]).sort_values("Date")
                hist["Year"] = hist["Date"].dt.year
                hist["Month"] = hist["Date"].dt.month
                annual_closes = hist.groupby("Year", as_index=False).tail(1).sort_values("Year").set_index("Year")["Close"]
                annual_rows = []
                current_year = int(hist["Year"].max())
                for year in range(max(2018, int(hist["Year"].min()) + 1), current_year + 1):
                    if year in annual_closes.index and (year - 1) in annual_closes.index:
                        ref_close = float(annual_closes.loc[year - 1])
                        end_close = float(annual_closes.loc[year])
                        annual_rows.append({"Year": f"{year} YTD" if year == current_year and hist["Date"].max().month < 12 else str(year), "Reference close": ref_close, "Year-end/latest close": end_close, "Return (%)": (end_close / ref_close - 1) * 100})
                if annual_rows:
                    annual_df = pd.DataFrame(annual_rows)
                    st.markdown("#### Comparative yearly performance")
                    st.dataframe(annual_df.style.format({"Reference close": "{:,.2f}", "Year-end/latest close": "{:,.2f}", "Return (%)": "{:+.2f}"}).map(lambda v: "color: #22c55e; font-weight: 700" if isinstance(v, (int, float, np.number)) and v > 0 else "color: #ef4444; font-weight: 700" if isinstance(v, (int, float, np.number)) and v < 0 else "", subset=["Return (%)"]), use_container_width=True, hide_index=True)
                    annual_fig = go.Figure(go.Bar(x=annual_df["Year"], y=annual_df["Return (%)"], marker_color=["#22c55e" if v >= 0 else "#ef4444" for v in annual_df["Return (%)"]], text=[f"{v:+.2f}%" for v in annual_df["Return (%)"]], textposition="outside", cliponaxis=False))
                    annual_fig.add_hline(y=0, line_color="#9ca3af", line_width=1)
                    annual_fig.update_layout(template="plotly_dark", title="NIFTY 50 Calendar-Year Returns (latest year is YTD)", yaxis_title="Return (%)", height=360, margin=dict(l=10, r=10, t=55, b=10), showlegend=False)
                    st.plotly_chart(annual_fig, use_container_width=True, config={"displaylogo": False}, key="nifty_annual_returns")
                else:
                    st.info("Not enough prior year-end data to calculate calendar-year returns.")
                month_ends = hist.groupby(["Year", "Month"], as_index=False).tail(1).sort_values("Date").copy()
                month_ends["Monthly return (%)"] = month_ends["Close"].pct_change() * 100
                month_ends.loc[month_ends.index[0], "Monthly return (%)"] = np.nan
                month_ends = month_ends[month_ends["Year"] >= 2018]
                years = list(range(2018, current_year + 1))
                heat = pd.DataFrame(index=years, columns=range(1, 13), dtype=float)
                for _, row in month_ends.iterrows():
                    y, m, val = int(row["Year"]), int(row["Month"]), row["Monthly return (%)"]
                    if y in heat.index and pd.notna(val):
                        heat.loc[y, m] = float(val)
                st.markdown("#### Monthly percentage returns heat map")
                st.caption("Each cell compares the month-end close with the previous available month-end close. Green = positive; red = negative; blank = unavailable. The first displayed month may use a prior-year reference close.")
                month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                z = heat.to_numpy(dtype=float)
                text_values = [[("" if pd.isna(v) else f"{v:.1f}") for v in row] for row in z]
                heat_fig = go.Figure(go.Heatmap(z=z, x=month_names, y=[str(y) for y in years], colorscale=[[0, "#991b1b"], [0.5, "#4b5563"], [1, "#047857"]], zmin=-10, zmax=10, zmid=0, text=text_values, texttemplate="%{text}", textfont={"size": 10}, colorbar={"title": "Monthly return (%)"}, hovertemplate="Year %{y}<br>%{x}: %{z:.2f}%<extra></extra>", xgap=2, ygap=2))
                heat_fig.update_layout(template="plotly_dark", title="Monthly NIFTY 50 Returns (%)", height=max(360, 38 * len(years) + 100), margin=dict(l=10, r=10, t=50, b=10), xaxis_title="", yaxis_title="Year")
                st.plotly_chart(heat_fig, use_container_width=True, config={"displaylogo": False}, key="nifty_monthly_return_heatmap")
                st.markdown("#### Interpretation and limitations")
                st.write("Returns are calculated from the daily closing prices returned by the public data source. The latest year is year-to-date when the calendar year is incomplete. Price returns exclude dividends and do not guarantee future performance.")
                st.caption(f"Source: Yahoo Finance via yfinance · Last returned daily bar: {hist['Date'].max():%d %b %Y} · app retrieval timestamp is not an exchange timestamp.")

    st.divider()
    st.caption("For research and monitoring only. Verify exchange timestamps and official sources before trading. Public widgets and public-source data may be delayed, incomplete or unavailable; this dashboard is not an execution system or investment advice.")

if active_page == "Research Tools":
    # Expanded research modules (13–22). Calculations use public-source data; personal journal data remains user-controlled.
    extra_tabs = [st.expander("13 Regime & trend strength", expanded=False), st.expander("14 Options analytics", expanded=False)]

    with extra_tabs[0]:
        st.caption("Market regime and trend strength are displayed in the main dashboard above.")

    with extra_tabs[1]:
        st.markdown("""<div style="font-size:clamp(24px,3vw,34px);font-weight:850;background:linear-gradient(90deg,#22c55e,#14b8a6);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Options analytics</div>""", unsafe_allow_html=True)
        st.write("Option-chain data for NIFTY-family indices and a broad list of F&O stocks is fetched from the authenticated FYERS Market Data API. Choose an underlying and expiry; availability depends on FYERS contract coverage.")
        # FYERS accepts the underlying equity symbol for stock-option chains.
        # Keep the list explicit so unsupported/expired contracts fail transparently rather than showing guessed data.
        option_underlying_labels = {
            "Index · NIFTY": "NSE:NIFTY50-INDEX",
            "Index · BANKNIFTY": "NSE:NIFTYBANK-INDEX",
            "Index · FINNIFTY": "NSE:FINNIFTY-INDEX",
            "Stock · 360ONE": "NSE:360ONE-EQ",
            "Stock · ABB": "NSE:ABB-EQ",
            "Stock · ABCAPITAL": "NSE:ABCAPITAL-EQ",
            "Stock · ABFRL": "NSE:ABFRL-EQ",
            "Stock · ACC": "NSE:ACC-EQ",
            "Stock · ADANIENSOL": "NSE:ADANIENSOL-EQ",
            "Stock · ADANIENT": "NSE:ADANIENT-EQ",
            "Stock · ADANIGREEN": "NSE:ADANIGREEN-EQ",
            "Stock · ADANIPORTS": "NSE:ADANIPORTS-EQ",
            "Stock · ALKEM": "NSE:ALKEM-EQ",
            "Stock · AMBER": "NSE:AMBER-EQ",
            "Stock · AMBUJACEM": "NSE:AMBUJACEM-EQ",
            "Stock · ANGELONE": "NSE:ANGELONE-EQ",
            "Stock · APLAPOLLO": "NSE:APLAPOLLO-EQ",
            "Stock · APOLLOHOSP": "NSE:APOLLOHOSP-EQ",
            "Stock · ASHOKLEY": "NSE:ASHOKLEY-EQ",
            "Stock · ASIANPAINT": "NSE:ASIANPAINT-EQ",
            "Stock · ASTRAL": "NSE:ASTRAL-EQ",
            "Stock · ATGL": "NSE:ATGL-EQ",
            "Stock · AUBANK": "NSE:AUBANK-EQ",
            "Stock · AUROPHARMA": "NSE:AUROPHARMA-EQ",
            "Stock · AXISBANK": "NSE:AXISBANK-EQ",
            "Stock · BAJAJ-AUTO": "NSE:BAJAJ-AUTO-EQ",
            "Stock · BAJAJFINSV": "NSE:BAJAJFINSV-EQ",
            "Stock · BAJFINANCE": "NSE:BAJFINANCE-EQ",
            "Stock · BALKRISIND": "NSE:BALKRISIND-EQ",
            "Stock · BANDHANBNK": "NSE:BANDHANBNK-EQ",
            "Stock · BANKBARODA": "NSE:BANKBARODA-EQ",
            "Stock · BANKINDIA": "NSE:BANKINDIA-EQ",
            "Stock · BEL": "NSE:BEL-EQ",
            "Stock · BHARATFORG": "NSE:BHARATFORG-EQ",
            "Stock · BHARTIARTL": "NSE:BHARTIARTL-EQ",
            "Stock · BHEL": "NSE:BHEL-EQ",
            "Stock · BIOCON": "NSE:BIOCON-EQ",
            "Stock · BPCL": "NSE:BPCL-EQ",
            "Stock · BRITANNIA": "NSE:BRITANNIA-EQ",
            "Stock · BSE": "NSE:BSE-EQ",
            "Stock · CANBK": "NSE:CANBK-EQ",
            "Stock · CANFINHOME": "NSE:CANFINHOME-EQ",
            "Stock · CDSL": "NSE:CDSL-EQ",
            "Stock · CGPOWER": "NSE:CGPOWER-EQ",
            "Stock · CHAMBLFERT": "NSE:CHAMBLFERT-EQ",
            "Stock · CHOLAFIN": "NSE:CHOLAFIN-EQ",
            "Stock · CIPLA": "NSE:CIPLA-EQ",
            "Stock · COALINDIA": "NSE:COALINDIA-EQ",
            "Stock · COFORGE": "NSE:COFORGE-EQ",
            "Stock · COLPAL": "NSE:COLPAL-EQ",
            "Stock · CONCOR": "NSE:CONCOR-EQ",
            "Stock · CROMPTON": "NSE:CROMPTON-EQ",
            "Stock · CUMMINSIND": "NSE:CUMMINSIND-EQ",
            "Stock · DABUR": "NSE:DABUR-EQ",
            "Stock · DALBHARAT": "NSE:DALBHARAT-EQ",
            "Stock · DELHIVERY": "NSE:DELHIVERY-EQ",
            "Stock · DEVYANI": "NSE:DEVYANI-EQ",
            "Stock · DIXON": "NSE:DIXON-EQ",
            "Stock · DLF": "NSE:DLF-EQ",
            "Stock · DMART": "NSE:DMART-EQ",
            "Stock · DRREDDY": "NSE:DRREDDY-EQ",
            "Stock · EICHERMOT": "NSE:EICHERMOT-EQ",
            "Stock · ETERNAL": "NSE:ETERNAL-EQ",
            "Stock · EXIDEIND": "NSE:EXIDEIND-EQ",
            "Stock · FEDERALBNK": "NSE:FEDERALBNK-EQ",
            "Stock · FORTIS": "NSE:FORTIS-EQ",
            "Stock · GAIL": "NSE:GAIL-EQ",
            "Stock · GLENMARK": "NSE:GLENMARK-EQ",
            "Stock · GMRINFRA": "NSE:GMRINFRA-EQ",
            "Stock · GMRAIRPORT": "NSE:GMRAIRPORT-EQ",
            "Stock · GNFC": "NSE:GNFC-EQ",
            "Stock · GODREJCP": "NSE:GODREJCP-EQ",
            "Stock · GODREJPROP": "NSE:GODREJPROP-EQ",
            "Stock · GRANULES": "NSE:GRANULES-EQ",
            "Stock · GRASIM": "NSE:GRASIM-EQ",
            "Stock · HAL": "NSE:HAL-EQ",
            "Stock · HAVELLS": "NSE:HAVELLS-EQ",
            "Stock · HCLTECH": "NSE:HCLTECH-EQ",
            "Stock · HDFCAMC": "NSE:HDFCAMC-EQ",
            "Stock · HDFCBANK": "NSE:HDFCBANK-EQ",
            "Stock · HDFCLIFE": "NSE:HDFCLIFE-EQ",
            "Stock · HEROMOTOCO": "NSE:HEROMOTOCO-EQ",
            "Stock · HINDALCO": "NSE:HINDALCO-EQ",
            "Stock · HINDCOPPER": "NSE:HINDCOPPER-EQ",
            "Stock · HINDPETRO": "NSE:HINDPETRO-EQ",
            "Stock · HINDUNILVR": "NSE:HINDUNILVR-EQ",
            "Stock · HINDZINC": "NSE:HINDZINC-EQ",
            "Stock · HUDCO": "NSE:HUDCO-EQ",
            "Stock · ICICIBANK": "NSE:ICICIBANK-EQ",
            "Stock · ICICIGI": "NSE:ICICIGI-EQ",
            "Stock · ICICIPRULI": "NSE:ICICIPRULI-EQ",
            "Stock · IDEA": "NSE:IDEA-EQ",
            "Stock · IDFCFIRSTB": "NSE:IDFCFIRSTB-EQ",
            "Stock · IEX": "NSE:IEX-EQ",
            "Stock · IIFL": "NSE:IIFL-EQ",
            "Stock · INDHOTEL": "NSE:INDHOTEL-EQ",
            "Stock · INDIANB": "NSE:INDIANB-EQ",
            "Stock · INDIGO": "NSE:INDIGO-EQ",
            "Stock · INDUSINDBK": "NSE:INDUSINDBK-EQ",
            "Stock · INDUSTOWER": "NSE:INDUSTOWER-EQ",
            "Stock · INFY": "NSE:INFY-EQ",
            "Stock · INOXWIND": "NSE:INOXWIND-EQ",
            "Stock · IOC": "NSE:IOC-EQ",
            "Stock · IRB": "NSE:IRB-EQ",
            "Stock · IRCTC": "NSE:IRCTC-EQ",
            "Stock · IREDA": "NSE:IREDA-EQ",
            "Stock · IRFC": "NSE:IRFC-EQ",
            "Stock · ITC": "NSE:ITC-EQ",
            "Stock · JINDALSTEL": "NSE:JINDALSTEL-EQ",
            "Stock · JIOFIN": "NSE:JIOFIN-EQ",
            "Stock · JKCEMENT": "NSE:JKCEMENT-EQ",
            "Stock · JSWENERGY": "NSE:JSWENERGY-EQ",
            "Stock · JSWSTEEL": "NSE:JSWSTEEL-EQ",
            "Stock · JUBLFOOD": "NSE:JUBLFOOD-EQ",
            "Stock · KALYANKJIL": "NSE:KALYANKJIL-EQ",
            "Stock · KEI": "NSE:KEI-EQ",
            "Stock · KFINTECH": "NSE:KFINTECH-EQ",
            "Stock · KOTAKBANK": "NSE:KOTAKBANK-EQ",
            "Stock · KPITTECH": "NSE:KPITTECH-EQ",
            "Stock · LALPATHLAB": "NSE:LALPATHLAB-EQ",
            "Stock · LAURUSLABS": "NSE:LAURUSLABS-EQ",
            "Stock · LICHSGFIN": "NSE:LICHSGFIN-EQ",
            "Stock · LICI": "NSE:LICI-EQ",
            "Stock · LODHA": "NSE:LODHA-EQ",
            "Stock · LT": "NSE:LT-EQ",
            "Stock · LTIM": "NSE:LTIM-EQ",
            "Stock · LTTS": "NSE:LTTS-EQ",
            "Stock · LUPIN": "NSE:LUPIN-EQ",
            "Stock · M&M": "NSE:M&M-EQ",
            "Stock · MANAPPURAM": "NSE:MANAPPURAM-EQ",
            "Stock · MANKIND": "NSE:MANKIND-EQ",
            "Stock · MARICO": "NSE:MARICO-EQ",
            "Stock · MARUTI": "NSE:MARUTI-EQ",
            "Stock · MAXHEALTH": "NSE:MAXHEALTH-EQ",
            "Stock · MAZDOC": "NSE:MAZDOC-EQ",
            "Stock · MCX": "NSE:MCX-EQ",
            "Stock · METROPOLIS": "NSE:METROPOLIS-EQ",
            "Stock · MFSL": "NSE:MFSL-EQ",
            "Stock · MOTHERSON": "NSE:MOTHERSON-EQ",
            "Stock · MPHASIS": "NSE:MPHASIS-EQ",
            "Stock · MRF": "NSE:MRF-EQ",
            "Stock · MUTHOOTFIN": "NSE:MUTHOOTFIN-EQ",
            "Stock · NATIONALUM": "NSE:NATIONALUM-EQ",
            "Stock · NAUKRI": "NSE:NAUKRI-EQ",
            "Stock · NBCC": "NSE:NBCC-EQ",
            "Stock · NCC": "NSE:NCC-EQ",
            "Stock · NESTLEIND": "NSE:NESTLEIND-EQ",
            "Stock · NHPC": "NSE:NHPC-EQ",
            "Stock · NMDC": "NSE:NMDC-EQ",
            "Stock · NTPC": "NSE:NTPC-EQ",
            "Stock · NYKAA": "NSE:NYKAA-EQ",
            "Stock · OBEROIRLTY": "NSE:OBEROIRLTY-EQ",
            "Stock · OFSS": "NSE:OFSS-EQ",
            "Stock · OIL": "NSE:OIL-EQ",
            "Stock · ONGC": "NSE:ONGC-EQ",
            "Stock · PAYTM": "NSE:PAYTM-EQ",
            "Stock · PEL": "NSE:PEL-EQ",
            "Stock · PERSISTENT": "NSE:PERSISTENT-EQ",
            "Stock · PETRONET": "NSE:PETRONET-EQ",
            "Stock · PFC": "NSE:PFC-EQ",
            "Stock · PGEL": "NSE:PGEL-EQ",
            "Stock · PHOENIXLTD": "NSE:PHOENIXLTD-EQ",
            "Stock · PIDILITIND": "NSE:PIDILITIND-EQ",
            "Stock · PIIND": "NSE:PIIND-EQ",
            "Stock · PNB": "NSE:PNB-EQ",
            "Stock · POLICYBZR": "NSE:POLICYBZR-EQ",
            "Stock · POLYCAB": "NSE:POLYCAB-EQ",
            "Stock · POONAWALLA": "NSE:POONAWALLA-EQ",
            "Stock · POWERGRID": "NSE:POWERGRID-EQ",
            "Stock · PRESTIGE": "NSE:PRESTIGE-EQ",
            "Stock · RBLBANK": "NSE:RBLBANK-EQ",
            "Stock · RECLTD": "NSE:RECLTD-EQ",
            "Stock · RELIANCE": "NSE:RELIANCE-EQ",
            "Stock · SAIL": "NSE:SAIL-EQ",
            "Stock · SBICARD": "NSE:SBICARD-EQ",
            "Stock · SBILIFE": "NSE:SBILIFE-EQ",
            "Stock · SBIN": "NSE:SBIN-EQ",
            "Stock · SHREECEM": "NSE:SHREECEM-EQ",
            "Stock · SHRIRAMFIN": "NSE:SHRIRAMFIN-EQ",
            "Stock · SIEMENS": "NSE:SIEMENS-EQ",
            "Stock · SONACOMS": "NSE:SONACOMS-EQ",
            "Stock · SRF": "NSE:SRF-EQ",
            "Stock · SUNPHARMA": "NSE:SUNPHARMA-EQ",
            "Stock · SUPREMEIND": "NSE:SUPREMEIND-EQ",
            "Stock · SYNGENE": "NSE:SYNGENE-EQ",
            "Stock · TATACONSUM": "NSE:TATACONSUM-EQ",
            "Stock · TATAELXSI": "NSE:TATAELXSI-EQ",
            "Stock · TATAMOTORS": "NSE:TATAMOTORS-EQ",
            "Stock · TATAPOWER": "NSE:TATAPOWER-EQ",
            "Stock · TATASTEEL": "NSE:TATASTEEL-EQ",
            "Stock · TCS": "NSE:TCS-EQ",
            "Stock · TECHM": "NSE:TECHM-EQ",
            "Stock · TIINDIA": "NSE:TIINDIA-EQ",
            "Stock · TITAGARH": "NSE:TITAGARH-EQ",
            "Stock · TITAN": "NSE:TITAN-EQ",
            "Stock · TORNTPHARM": "NSE:TORNTPHARM-EQ",
            "Stock · TORNTPOWER": "NSE:TORNTPOWER-EQ",
            "Stock · TRENT": "NSE:TRENT-EQ",
            "Stock · TVSMOTOR": "NSE:TVSMOTOR-EQ",
            "Stock · UBL": "NSE:UBL-EQ",
            "Stock · ULTRACEMCO": "NSE:ULTRACEMCO-EQ",
            "Stock · UNOMINDA": "NSE:UNOMINDA-EQ",
            "Stock · UPL": "NSE:UPL-EQ",
            "Stock · VBL": "NSE:VBL-EQ",
            "Stock · VEDL": "NSE:VEDL-EQ",
            "Stock · VOLTAS": "NSE:VOLTAS-EQ",
            "Stock · WIPRO": "NSE:WIPRO-EQ",
            "Stock · YESBANK": "NSE:YESBANK-EQ",
            "Stock · ZOMATO": "NSE:ZOMATO-EQ",
            "Stock · ZYDUSLIFE": "NSE:ZYDUSLIFE-EQ",
            "Stock · ADANIPOWER": "NSE:ADANIPOWER-EQ",
            "Stock · COCHINSHIP": "NSE:COCHINSHIP-EQ",
            "Stock · HYUNDAI": "NSE:HYUNDAI-EQ",
            "Stock · MOTILALOFS": "NSE:MOTILALOFS-EQ",
            "Stock · NAM-INDIA": "NSE:NAM-INDIA-EQ",
            "Stock · VMM": "NSE:VMM-EQ",
            "Stock · ARE&M": "NSE:ARE&M-EQ",
            "Stock · PATANJALI": "NSE:PATANJALI-EQ",
        }
        # Searchable selector with simple index/stock filters; the full mapping remains available.
        selector_col1, selector_col2 = st.columns([2, 1])
        option_search = selector_col1.text_input(
            "Search F&O stock or index",
            placeholder="Type a symbol, e.g. RELIANCE, HDFCBANK, NIFTY",
            key="option_chain_symbol_search",
        ).strip().upper()
        option_category = selector_col2.selectbox(
            "Instrument type",
            ["All", "Stocks only", "Indices only"],
            key="option_chain_instrument_filter",
        )
        filtered_underlyings = [
            label for label in option_underlying_labels
            if (not option_search or option_search in label.upper())
            and (
                option_category == "All"
                or (option_category == "Stocks only" and label.startswith("Stock · "))
                or (option_category == "Indices only" and label.startswith("Index · "))
            )
        ]
        if not filtered_underlyings:
            st.warning("No matching instrument. Try another symbol or select All.")
            st.stop()
        option_underlying = st.selectbox(
            f"Underlying ({len(filtered_underlyings)} matches)",
            filtered_underlyings,
            key="auto_opt_underlying_searchable",
        )
        if not st.session_state.get("fyers_access_token") or not fyers_credentials():
            st.warning("Connect FYERS in the sidebar to load the live option chain, PCR, open interest, max pain and Greeks. No values are estimated when disconnected.")
        else:
            app_id = fyers_credentials()[0]
            access_token = st.session_state["fyers_access_token"]
            with st.spinner("Fetching available expiries from FYERS…"):
                base_chain, base_error = fyers_option_chain(app_id, access_token, option_underlying_labels[option_underlying], strikecount=10)
            if base_error:
                st.error(f"FYERS option-chain data unavailable: {base_error}")
                st.caption("Check that your FYERS API app has market-data access and that your session token is still valid.")
            else:
                expiry_rows = base_chain.get("expiryData") or []
                expiry_labels = {f'{row.get("date", "Unknown expiry")} · {row.get("expiry", "")}': str(row.get("expiry", "")) for row in expiry_rows if row.get("expiry") is not None}
                if expiry_labels:
                    selected_expiry_label = st.selectbox("Expiry", list(expiry_labels.keys()), key="fyers_option_expiry")
                    selected_expiry = expiry_labels[selected_expiry_label]
                    with st.spinner("Loading selected FYERS option chain…"):
                        chain_data, chain_error = fyers_option_chain(app_id, access_token, option_underlying_labels[option_underlying], strikecount=10, expiry_timestamp=selected_expiry)
                else:
                    chain_data, chain_error = base_chain, None
                    st.info("FYERS did not provide a separate expiry list; displaying the returned chain.")
                if chain_error:
                    st.error(f"Could not load selected expiry: {chain_error}")
                else:
                    chain_rows = chain_data.get("optionsChain") or []
                    call_rows = [row for row in chain_rows if str(row.get("option_type", "")).upper() == "CE"]
                    put_rows = [row for row in chain_rows if str(row.get("option_type", "")).upper() == "PE"]
                    spot_row = next((row for row in chain_rows if row.get("option_type", "") == "" or float(row.get("strike_price", 0) or 0) < 0), {})
                    calls_by_strike = {float(row["strike_price"]): row for row in call_rows if row.get("strike_price") is not None}
                    puts_by_strike = {float(row["strike_price"]): row for row in put_rows if row.get("strike_price") is not None}
                    strikes = sorted(set(calls_by_strike) | set(puts_by_strike))
                    call_oi = chain_data.get("callOi")
                    put_oi = chain_data.get("putOi")
                    if call_oi is None:
                        call_oi = sum(float(row.get("oi") or 0) for row in call_rows)
                    if put_oi is None:
                        put_oi = sum(float(row.get("oi") or 0) for row in put_rows)
                    pcr = float(put_oi) / float(call_oi) if call_oi and float(call_oi) != 0 else np.nan
                    spot = spot_row.get("ltp", spot_row.get("fp"))
                    a, b, c, d = st.columns(4)
                    a.metric("Underlying LTP", fmt(spot))
                    b.metric("Put/Call OI ratio", fmt(pcr), help="Aggregate put open interest divided by aggregate call open interest for the returned chain.")
                    c.metric("Call open interest", fmt(call_oi, 0))
                    d.metric("Put open interest", fmt(put_oi, 0))
                    # Max pain: settlement price that minimizes combined intrinsic payout using returned strike-level OI.
                    pain_rows = []
                    for settlement in strikes:
                        call_payout = sum(float(row.get("oi") or 0) * max(settlement - strike, 0) for strike, row in calls_by_strike.items())
                        put_payout = sum(float(row.get("oi") or 0) * max(strike - settlement, 0) for strike, row in puts_by_strike.items())
                        pain_rows.append({"Settlement candidate": settlement, "Combined payout": call_payout + put_payout})
                    max_pain = min(pain_rows, key=lambda row: row["Combined payout"])["Settlement candidate"] if pain_rows else np.nan
                    nearest_atm = min(strikes, key=lambda strike: abs(strike - float(spot))) if strikes and spot is not None else None
                    atm_call = calls_by_strike.get(nearest_atm, {})
                    atm_put = puts_by_strike.get(nearest_atm, {})
                    straddle = float(atm_call.get("ltp") or 0) + float(atm_put.get("ltp") or 0) if nearest_atm is not None and (atm_call or atm_put) else np.nan
                    e, f = st.columns(2)
                    e.metric("Max pain (returned strikes)", fmt(max_pain))
                    f.metric("ATM straddle premium", fmt(straddle), help="Call plus put LTP at the nearest returned strike to the underlying LTP.")
                    table_rows = []
                    for strike in strikes:
                        ce, pe = calls_by_strike.get(strike, {}), puts_by_strike.get(strike, {})
                        ce_g, pe_g = ce.get("greeks") or {}, pe.get("greeks") or {}
                        table_rows.append({
                            "Strike": strike,
                            "CE LTP": ce.get("ltp"), "CE Chg %": ce.get("ltpchp"), "CE OI": ce.get("oi"), "CE OI chg": ce.get("oich"), "CE IV": ce_g.get("iv"), "CE Delta": ce_g.get("delta"),
                            "PE LTP": pe.get("ltp"), "PE Chg %": pe.get("ltpchp"), "PE OI": pe.get("oi"), "PE OI chg": pe.get("oich"), "PE IV": pe_g.get("iv"), "PE Delta": pe_g.get("delta"),
                        })
                    chain_frame = pd.DataFrame(table_rows)
                    if nearest_atm is not None:
                        chain_frame["ATM"] = chain_frame["Strike"].eq(nearest_atm).map({True: "ATM", False: ""})
                        ordered = ["ATM", "Strike"] + [col for col in chain_frame.columns if col not in {"ATM", "Strike"}]
                        chain_frame = chain_frame[ordered]
                    st.dataframe(chain_frame, use_container_width=True, hide_index=True)
                    st.download_button("Download FYERS option chain CSV", chain_frame.to_csv(index=False).encode("utf-8"), f"{option_underlying.split(' · ')[-1].lower()}_fyers_option_chain.csv", "text/csv")
                    st.caption(f"Source: FYERS Option Chain API · selected {option_underlying} ({option_underlying_labels[option_underlying]}) · returned strikes: {len(strikes)} · retrieved {datetime.now(ZoneInfo('Asia/Kolkata')):%d %b %Y %H:%M:%S IST}. Max pain is calculated only across the returned strikes, not the entire market chain.")
        st.markdown("[FYERS Option Chain API documentation](https://fyers.in/api-docs/v3/api/market-data/option-chain) · [Official NSE option chain](https://www.nseindia.com/option-chain)")

    st.markdown("""<div style="font-size:clamp(28px,4vw,42px);font-weight:850;letter-spacing:-1.2px;line-height:1.15;margin:8px 0 6px;background:linear-gradient(90deg,#19e6a0,#29c7d6,#4aa8ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Liquidity Board</div>""", unsafe_allow_html=True)
    st.caption("Ranked daily-candle setups · green = bullish, red = bearish. Public data may be delayed.")
    with st.expander("Scan bullish/bearish setups and liquidity sweeps", expanded=False):
        ob_lookback = st.selectbox("Structure lookback", ["20 sessions", "40 sessions", "60 sessions"], index=0, key="ob_lookback")
        ob_volume_mode = st.selectbox(
            "Volume confirmation",
            ["Off", "On — require at least 1.2× 20-day average"],
            index=0,
            key="ob_volume_mode_select",
            help="When On, liquidity-sweep signals are confirmed only when the latest volume is at least 1.2 times the previous 20-session average."
        )
        ob_volume_filter = ob_volume_mode.startswith("On")
        ob_scan = st.button("Scan NIFTY 50 liquid stocks", key="ob_scan_button", type="primary")
        if ob_scan:
            get_history.clear()
            ob_days = int(ob_lookback.split()[0])
            ob_symbols = [
                "SBIN.NS", "AXISBANK.NS", "TITAN.NS", "INFY.NS", "WIPRO.NS",
                "HCLTECH.NS", "HDFCBANK.NS", "ICICIBANK.NS", "RELIANCE.NS", "TCS.NS",
                "LT.NS", "BHARTIARTL.NS", "BAJFINANCE.NS", "TRENT.NS", "BEL.NS",
                "SUNPHARMA.NS", "MARUTI.NS", "TATAMOTORS.NS", "NTPC.NS", "ADANIPORTS.NS"
            ]
            ob_rows = []
            with st.spinner("Scanning daily candles and volume…"):
                for ob_symbol in ob_symbols:
                    ob_df, ob_error = get_history(ob_symbol, "6mo", "1d")
                    if ob_df.empty or len(ob_df) < max(ob_days + 2, 25) or not {"Open","High","Low","Close","Volume"}.issubset(ob_df.columns):
                        continue
                    ob_df = ob_df.dropna(subset=["Open","High","Low","Close"]).copy()
                    last = ob_df.iloc[-1]
                    prior = ob_df.iloc[-ob_days-1:-1]
                    if prior.empty:
                        continue
                    prev_high = float(prior["High"].max())
                    prev_low = float(prior["Low"].min())
                    close = float(last["Close"])
                    open_ = float(last["Open"])
                    high = float(last["High"])
                    low = float(last["Low"])
                    prev_close = float(ob_df["Close"].iloc[-2])
                    day_change = (close / prev_close - 1) * 100 if prev_close else np.nan
                    avg_vol = pd.to_numeric(ob_df["Volume"].iloc[-21:-1], errors="coerce").mean()
                    last_vol = pd.to_numeric(last.get("Volume"), errors="coerce")
                    volume_ratio = float(last_vol / avg_vol) if pd.notna(last_vol) and pd.notna(avg_vol) and avg_vol > 0 else np.nan
                    sweep_low = low < prev_low and close > prev_low
                    sweep_high = high > prev_high and close < prev_high
                    volume_ok = (pd.notna(volume_ratio) and volume_ratio >= 1.2) if ob_volume_filter else True
                    # Heuristic demand/supply zones: last opposing candle before a 3-candle displacement.
                    recent = ob_df.tail(8).reset_index(drop=True)
                    demand_zone = None
                    supply_zone = None
                    for j in range(len(recent)-2, 0, -1):
                        candle = recent.iloc[j]
                        next_candle = recent.iloc[j+1]
                        if float(candle["Close"]) < float(candle["Open"]) and float(next_candle["Close"]) > float(candle["High"]):
                            demand_zone = (float(candle["Low"]), float(max(candle["Open"], candle["Close"])))
                            break
                    for j in range(len(recent)-2, 0, -1):
                        candle = recent.iloc[j]
                        next_candle = recent.iloc[j+1]
                        if float(candle["Close"]) > float(candle["Open"]) and float(next_candle["Close"]) < float(candle["Low"]):
                            supply_zone = (float(min(candle["Open"], candle["Close"])), float(candle["High"]))
                            break
                    if sweep_low and volume_ok:
                        bias, reason = "Bullish", "Sell-side liquidity sweep"
                    elif sweep_high and volume_ok:
                        bias, reason = "Bearish", "Buy-side liquidity sweep"
                    elif close > prev_high and day_change > 0:
                        bias, reason = "Bullish", f"Breakout above {ob_days}-session high"
                    elif close < prev_low and day_change < 0:
                        bias, reason = "Bearish", f"Breakdown below {ob_days}-session low"
                    elif close > open_ and day_change > 0:
                        bias, reason = "Bullish", "Positive daily candle"
                    elif close < open_ and day_change < 0:
                        bias, reason = "Bearish", "Negative daily candle"
                    else:
                        bias, reason = "Mixed", "No clear daily direction"
                    ob_rows.append({
                        "Symbol": ob_symbol.removesuffix(".NS"),
                        "Bias": bias,
                        "Daily change (%)": day_change,
                        "Volume / 20D avg": volume_ratio,
                        "Liquidity event": "Sweep low · bullish reversal proxy" if sweep_low else "Sweep high · bearish reversal proxy" if sweep_high else "None detected",
                        "Setup": reason,
                        "Demand zone (approx.)": f"{demand_zone[0]:.2f}–{demand_zone[1]:.2f}" if demand_zone else "Not detected",
                        "Supply zone (approx.)": f"{supply_zone[0]:.2f}–{supply_zone[1]:.2f}" if supply_zone else "Not detected",
                        "Latest candle": last["Date"].strftime("%d %b %Y"),
                    })
            ob_results = pd.DataFrame(ob_rows)
            if ob_results.empty:
                st.warning("No usable OHLCV data returned. Try again later; no sample values are substituted.")
            else:
                ob_results = ob_results.sort_values("Daily change (%)", ascending=False, na_position="last")
                st.session_state["ob_scan_results"] = ob_results
        if "ob_scan_results" in st.session_state:
            ob_results = st.session_state["ob_scan_results"]
            bull, bear = st.columns(2)
            bullish = ob_results[ob_results["Bias"] == "Bullish"].sort_values("Daily change (%)", ascending=False).head(3)
            bearish = ob_results[ob_results["Bias"] == "Bearish"].sort_values("Daily change (%)", ascending=True).head(3)
            with bull:
                st.markdown("""<div style="font-size:20px;font-weight:750;color:#20dda0;margin:8px 0 12px;">↗ Strongest bullish setups</div>""", unsafe_allow_html=True)
                if bullish.empty:
                    st.info("No bullish setups detected.")
                else:
                    for rank, (_, item) in enumerate(bullish.iterrows(), 1):
                        vol_label = f"{item['Volume / 20D avg']:.2f}× 20D avg volume" if pd.notna(item["Volume / 20D avg"]) else "Volume unavailable"
                        st.markdown(
                            f'<div style="background:#0d1219;border:1px solid #24313d;border-left:4px solid #20dda0;border-radius:18px;padding:14px 16px;margin:0 0 10px 0;">'
                            f'<div style="display:flex;justify-content:space-between;gap:8px;align-items:center;">'
                            f'<span style="font-size:17px;font-weight:750;color:#f3f6fa;">{rank}. {item["Symbol"]}</span>'
                            f'<span style="font-size:17px;font-weight:750;color:#20dda0;">{item["Daily change (%)"]:+.2f}%</span></div>'
                            f'<div style="color:#c5d0dc;font-size:13px;margin-top:8px;">{item["Setup"]}</div>'
                            f'<div style="color:#7eeac1;font-size:12px;margin-top:5px;">✓ {vol_label}</div></div>',
                            unsafe_allow_html=True,
                        )
            with bear:
                st.markdown("""<div style="font-size:20px;font-weight:750;color:#ff647c;margin:8px 0 12px;">↘ Strongest bearish setups</div>""", unsafe_allow_html=True)
                if bearish.empty:
                    st.info("No bearish setups detected.")
                else:
                    for rank, (_, item) in enumerate(bearish.iterrows(), 1):
                        vol_label = f"{item['Volume / 20D avg']:.2f}× 20D avg volume" if pd.notna(item["Volume / 20D avg"]) else "Volume unavailable"
                        st.markdown(
                            f'<div style="background:#0d1219;border:1px solid #24313d;border-left:4px solid #ff647c;border-radius:18px;padding:14px 16px;margin:0 0 10px 0;">'
                            f'<div style="display:flex;justify-content:space-between;gap:8px;align-items:center;">'
                            f'<span style="font-size:17px;font-weight:750;color:#f3f6fa;">{rank}. {item["Symbol"]}</span>'
                            f'<span style="font-size:17px;font-weight:750;color:#ff647c;">{item["Daily change (%)"]:+.2f}%</span></div>'
                            f'<div style="color:#c5d0dc;font-size:13px;margin-top:8px;">{item["Setup"]}</div>'
                            f'<div style="color:#ff9aaa;font-size:12px;margin-top:5px;">✓ {vol_label}</div></div>',
                            unsafe_allow_html=True,
                        )
            st.markdown("""<div style="font-size:clamp(26px,3.5vw,36px);font-weight:850;letter-spacing:-1px;margin:20px 0 10px;background:linear-gradient(90deg,#19e6a0,#29c7d6,#4aa8ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Order Block Charts</div>""", unsafe_allow_html=True)
            zone_cols = st.columns(2)
            with zone_cols[0]:
                st.markdown("""<div style="background:#0d1219;border:1px solid #24313d;border-radius:16px;padding:13px 15px;margin-bottom:8px;"><span style="color:#20dda0;font-weight:750;">✓ Demand zones</span><div style="color:#c5d0dc;font-size:13px;margin-top:5px;">Potential support areas from bullish displacement candles</div></div>""", unsafe_allow_html=True)
            with zone_cols[1]:
                st.markdown("""<div style="background:#0d1219;border:1px solid #24313d;border-radius:16px;padding:13px 15px;margin-bottom:8px;"><span style="color:#ff647c;font-weight:750;">✓ Supply zones</span><div style="color:#c5d0dc;font-size:13px;margin-top:5px;">Potential resistance areas from bearish displacement candles</div></div>""", unsafe_allow_html=True)
            st.dataframe(ob_results, use_container_width=True, hide_index=True)
            st.download_button("Download liquidity scan (CSV)", ob_results.to_csv(index=False).encode("utf-8"), "liquidity_order_block_watchlist.csv", "text/csv", key="ob_scan_download")
            st.warning("Order blocks and liquidity sweeps here are simplified OHLCV heuristics, not confirmed institutional orders, market depth or guaranteed reversal signals. Data may be delayed. Use a stop-loss and verify prices with your broker.")


    @st.cache_data(ttl=21600, show_spinner=False)
    def get_turnaround_constituents():
        sources = {
            "Mid-cap": "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap150list.csv",
            "Small-cap": "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap250list.csv",
        }
        rows = []
        errors = []
        for segment, url in sources.items():
            try:
                response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
                response.raise_for_status()
                from io import StringIO
                frame = pd.read_csv(StringIO(response.text))
                symbol_col = next((c for c in frame.columns if str(c).strip().lower() == "symbol"), None)
                name_col = next((c for c in frame.columns if str(c).strip().lower() in ("company name", "companyname")), None)
                if symbol_col is None:
                    errors.append(f"{segment} constituent list did not contain a Symbol column.")
                    continue
                for _, row in frame.iterrows():
                    symbol = str(row.get(symbol_col, "")).strip()
                    if symbol and symbol.lower() != "nan":
                        rows.append({"Symbol": symbol, "Company": str(row.get(name_col, symbol)).strip() if name_col else symbol, "Segment": segment, "Ticker": symbol + ".NS"})
            except Exception as exc:
                errors.append(f"{segment} constituent list unavailable ({exc.__class__.__name__}).")
        if not rows:
            return pd.DataFrame(), "; ".join(errors) if errors else "No constituents returned."
        return pd.DataFrame(rows).drop_duplicates(subset=["Ticker"]), "; ".join(errors) if errors else None

    @st.cache_data(ttl=21600, show_spinner=False)
    def get_one_turnaround_fundamentals(ticker: str, segment: str, company: str):
        """Read quarterly income-statement data only; return no row when the source lacks enough data."""
        try:
            q = yf.Ticker(ticker).quarterly_income_stmt
            if q is None or q.empty or q.shape[1] < 2:
                return None
            q = q.copy()
            q.columns = pd.to_datetime(q.columns, errors="coerce")
            q = q.loc[:, ~q.columns.isna()].sort_index(axis=1, ascending=False)
            if q.shape[1] < 2:
                return None
            def metric(names, col):
                for name in names:
                    if name in q.index:
                        try:
                            value = pd.to_numeric(q.loc[name, col], errors="coerce")
                            if pd.notna(value):
                                return float(value)
                        except Exception:
                            pass
                return np.nan
            rev_names = ["Total Revenue", "Operating Revenue", "Revenue"]
            profit_names = ["Net Income", "Net Income Common Stockholders", "Net Income From Continuing Operation Net Minority Interest"]
            op_names = ["Operating Income", "EBIT"]
            dates = list(q.columns)
            rev_now, rev_prev = metric(rev_names, dates[0]), metric(rev_names, dates[1])
            profit_now, profit_prev = metric(profit_names, dates[0]), metric(profit_names, dates[1])
            op_now = metric(op_names, dates[0])
            # Prefer year-on-year comparisons when a matching quarter four periods back exists.
            rev_base = metric(rev_names, dates[4]) if len(dates) >= 5 else np.nan
            profit_base = metric(profit_names, dates[4]) if len(dates) >= 5 else np.nan
            op_base = metric(op_names, dates[4]) if len(dates) >= 5 else np.nan
            if not np.isfinite(rev_now) or rev_now <= 0 or not np.isfinite(profit_now):
                return None
            rev_yoy = (rev_now / rev_base - 1) * 100 if np.isfinite(rev_base) and rev_base > 0 else np.nan
            if np.isfinite(profit_base) and profit_base != 0:
                profit_yoy = (profit_now / abs(profit_base) - 1) * 100 if profit_base > 0 else np.nan
            else:
                profit_yoy = np.nan
            margin_now = op_now / rev_now * 100 if np.isfinite(op_now) else np.nan
            margin_prev = metric(op_names, dates[1]) / rev_prev * 100 if np.isfinite(metric(op_names, dates[1])) and np.isfinite(rev_prev) and rev_prev > 0 else np.nan
            # A recovery from a loss to profit is explicitly flagged; growth rates across negative bases are not fabricated.
            loss_to_profit = np.isfinite(profit_base) and profit_base < 0 and profit_now > 0
            improving_profit = np.isfinite(profit_yoy) and profit_yoy >= 15
            improving_sales = np.isfinite(rev_yoy) and rev_yoy >= 10
            margin_improving = np.isfinite(margin_now) and np.isfinite(margin_prev) and margin_now > margin_prev
            signals = sum([improving_sales, improving_profit, margin_improving, loss_to_profit])
            if signals < 2:
                return None
            latest_date = dates[0].strftime("%Y-%m-%d") if hasattr(dates[0], "strftime") else str(dates[0])
            return {
                "Company": company, "Symbol": ticker.replace(".NS", ""), "Segment": segment,
                "Latest quarter": latest_date, "Sales growth YoY %": round(rev_yoy, 1) if np.isfinite(rev_yoy) else np.nan,
                "Profit growth YoY %": round(profit_yoy, 1) if np.isfinite(profit_yoy) else ("Loss → profit" if loss_to_profit else np.nan),
                "Operating margin %": round(margin_now, 1) if np.isfinite(margin_now) else np.nan,
                "Margin improved QoQ": bool(margin_improving) if np.isfinite(margin_now) and np.isfinite(margin_prev) else "Insufficient data",
                "Turnaround signals": int(signals),
                "Reason flagged": ", ".join([label for label, ok in [
                    ("Sales growth ≥10% YoY", improving_sales),
                    ("Profit growth ≥15% YoY", improving_profit),
                    ("Loss-to-profit recovery", loss_to_profit),
                    ("Operating margin improved QoQ", margin_improving),
                ] if ok]),
                "Source": "Yahoo Finance quarterly income statement",
            }
        except Exception:
            return None

    def run_turnaround_scan(segments: tuple[str, ...]):
        universe, universe_error = get_turnaround_constituents()
        if universe.empty:
            return pd.DataFrame(), universe_error or "Index constituent data unavailable."
        universe = universe[universe["Segment"].isin(segments)]
        # A modest worker pool keeps the screen practical while covering the selected index constituents.
        from concurrent.futures import ThreadPoolExecutor, as_completed
        found = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(get_one_turnaround_fundamentals, row["Ticker"], row["Segment"], row["Company"]) for _, row in universe.iterrows()]
            for future in as_completed(futures):
                try:
                    item = future.result()
                    if item:
                        found.append(item)
                except Exception:
                    continue
        result = pd.DataFrame(found)
        if not result.empty:
            # Rank candidates using transparent, capped fundamentals signals so extreme
            # one-quarter growth does not dominate the entire watchlist.
            sales = pd.to_numeric(result["Sales growth YoY %"], errors="coerce").clip(lower=0, upper=50).fillna(0)
            profit = pd.to_numeric(result["Profit growth YoY %"], errors="coerce").clip(lower=0, upper=50).fillna(0)
            signals = pd.to_numeric(result["Turnaround signals"], errors="coerce").fillna(0).clip(0, 4)
            margin_improved = result["Margin improved QoQ"].map(lambda value: value is True or str(value).strip().lower() == "true").astype(int)
            loss_to_profit = result["Profit growth YoY %"].astype(str).str.contains("Loss", case=False, na=False).astype(int)
            result["Turnaround Score"] = (
                signals / 4 * 40
                + sales / 50 * 25
                + profit / 50 * 25
                + margin_improved * 10
                + loss_to_profit * 5
            ).clip(upper=100).round(1)
            result = result.sort_values(
                ["Turnaround Score", "Turnaround signals", "Sales growth YoY %"],
                ascending=[False, False, False], na_position="last"
            ).reset_index(drop=True)
        return result, universe_error

    st.markdown("""<div style="font-size:clamp(28px,4vw,42px);font-weight:850;letter-spacing:-1.2px;line-height:1.15;margin:8px 0 6px;background:linear-gradient(90deg,#19e6a0,#29c7d6,#4aa8ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Turnaround Board</div>""", unsafe_allow_html=True)
    st.caption("Small-cap + mid-cap candidates · improving sales, profit recovery and operating margins. Public data may be delayed or incomplete.")
    with st.expander("Scan small-cap / mid-cap turnaround stocks", expanded=False):
        st.write("Scans current Nifty Midcap 150 and Nifty Smallcap 250 constituents. Newly qualifying stocks can appear when the source data updates. Research watchlist only, not a buy signal.")
        segment_choice = st.multiselect("Segments to scan", ["Mid-cap", "Small-cap"], default=["Mid-cap", "Small-cap"], key="turnaround_segments")
        st.caption("Fundamentals: Yahoo Finance quarterly income statements · Constituents: Nifty Indices CSV lists · Cached for up to 6 hours. Initial scans may take a few minutes.")
        auto_turnaround_scan = st.checkbox(
            "Automatically refresh turnaround scan when dashboard refreshes",
            value=False,
            key="auto_turnaround_scan_enabled",
            help="Opt-in because a first scan can take several minutes. Fundamental source data is cached for up to 6 hours."
        )
        turnaround_scan_clicked = st.button("Scan / refresh turnaround stocks", type="primary", key="run_auto_turnaround_scan", disabled=not segment_choice)
        if turnaround_scan_clicked:
            get_turnaround_constituents.clear()
            get_one_turnaround_fundamentals.clear()
        if (turnaround_scan_clicked or auto_turnaround_scan) and segment_choice:
            with st.spinner("Scanning index constituents for improving fundamentals. This can take a few minutes…"):
                scan_df, scan_warning = run_turnaround_scan(tuple(sorted(segment_choice)))
            previous_scan = st.session_state.get("auto_turnaround_scan_results", pd.DataFrame())
            if not scan_df.empty:
                current_symbols = set(scan_df["Symbol"].astype(str))
                if isinstance(previous_scan, pd.DataFrame) and not previous_scan.empty and "Symbol" in previous_scan.columns:
                    previous_symbols = set(previous_scan["Symbol"].astype(str))
                    scan_df["Status"] = scan_df["Symbol"].astype(str).map(
                        lambda symbol: "🆕 NEW" if symbol not in previous_symbols else "Existing"
                    )
                else:
                    # First scan is the baseline; later scans can identify newly qualifying names.
                    scan_df["Status"] = "Baseline"
            st.session_state["auto_turnaround_scan_results"] = scan_df
            st.session_state["auto_turnaround_scan_time"] = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M:%S IST")
            st.session_state["auto_turnaround_scan_segments"] = ", ".join(segment_choice)
            st.session_state["auto_turnaround_scan_warning"] = scan_warning
        scan_df = st.session_state.get("auto_turnaround_scan_results", pd.DataFrame())
        if st.session_state.get("auto_turnaround_scan_time"):
            st.caption("Last scan: " + st.session_state["auto_turnaround_scan_time"] + " · Segments: " + st.session_state.get("auto_turnaround_scan_segments", ""))
        if st.session_state.get("auto_turnaround_scan_warning"):
            st.warning(st.session_state["auto_turnaround_scan_warning"])
        if isinstance(scan_df, pd.DataFrame) and not scan_df.empty:
            new_count = int(scan_df["Status"].eq("🆕 NEW").sum()) if "Status" in scan_df.columns else 0
            st.success(f"{len(scan_df)} potential turnaround candidate(s) matched the current rules · {new_count} newly qualifying since the previous scan.")
            display_cols = ["Status", "Turnaround Score"] + [col for col in scan_df.columns if col not in ("Status", "Turnaround Score")]
            st.dataframe(scan_df[display_cols], use_container_width=True, hide_index=True, height=520)
            st.download_button("Download turnaround watchlist CSV", scan_df.to_csv(index=False).encode("utf-8"), file_name="small_midcap_turnaround_watchlist.csv", mime="text/csv", key="download_auto_turnaround_csv")
            st.caption("Missing metrics remain blank. Profit growth across a negative comparison base is not calculated; loss-to-profit is flagged separately. Debt, cash flow and valuation are not screened in this first version because quarterly statement coverage is inconsistent.")
        elif "auto_turnaround_scan_time" in st.session_state:
            st.info("No candidates met the current rules, or the data provider returned insufficient quarterly data. This is not proof that no turnaround stocks exist.")
        else:
            st.info("Select segments and press Scan / refresh to generate the first watchlist. Re-run after market-data refresh to catch new qualifying stocks.")

if active_page == "News Intelligence":
    try:
        from news_intelligence import render_news_intelligence
        render_news_intelligence(MICRO_SECTORS)
    except Exception as news_error:
        st.error(
            f"News Intelligence failed: {type(news_error).__name__}: {news_error}"
        )
        st.caption("The rest of the Market Terminal remains available. Please share this exact error if it appears.")

