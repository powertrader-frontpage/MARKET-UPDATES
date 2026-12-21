"""Lazy FYERS-only ADX/DMI scan. Existing rotation rules are not modified."""
import time
from io import StringIO
import numpy as np
import pandas as pd
import requests
import streamlit as st

from fyers_adx_dmi_engine import IST, FRAMES, BULL_ZONES, BEAR_ZONES, aggregate_bars, latest_signals
from fyers_rs_provider_symbols import provider_symbol
from rsi_adx_strength_scanner import _ohlcv_for_symbol

HISTORY_URL = "https://api-t1.fyers.in/data/history"
FNO_URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"


class RateLimited(Exception):
    pass


@st.cache_data(ttl=180, max_entries=1200, show_spinner=False)
def history(app_id, token, symbol, resolution):
    now = pd.Timestamp.now(tz=IST)
    days = 365 if resolution == "D" else 90
    response = requests.get(HISTORY_URL, params={
        "symbol":symbol,"resolution":resolution,"date_format":"1",
        "range_from":str((now-pd.Timedelta(days=days)).date()),
        "range_to":str(now.date()),"cont_flag":"1"},
        headers={"Authorization":f"{app_id}:{token}"},timeout=20)
    if response.status_code==429:
        raise RateLimited("FYERS rate limit")
    response.raise_for_status()
    payload=response.json()
    if payload.get("s")!="ok":
        message=str(payload.get("message","History unavailable"))
        if "limit" in message.lower() or "too many" in message.lower():
            raise RateLimited("FYERS rate limit")
        raise ValueError("FYERS history unavailable")
    rows=payload.get("candles",[])
    if not rows:
        raise ValueError("No FYERS candles")
    f=pd.DataFrame([r[:6] for r in rows], columns=["Epoch","Open","High","Low","Close","Volume"])
    f.index=pd.to_datetime(f.pop("Epoch"),unit="s",utc=True).dt.tz_convert(IST)
    f=f.apply(pd.to_numeric,errors="coerce").sort_index()
    f=f[~f.index.duplicated(keep="last")]
    f=f.dropna()
    f=f.loc[(f.High>=f.Low)&(f.Close>0)&(f.Volume>=0)]
    if f.empty:
        raise ValueError("No valid FYERS candles")
    return f


@st.cache_data(ttl=3600,show_spinner=False)
def fno_symbols():
    response=requests.get(FNO_URL,headers={"User-Agent":"Mozilla/5.0"},timeout=15)
    response.raise_for_status()
    f=pd.read_csv(StringIO(response.text),dtype=str)
    f.columns=f.columns.str.strip().str.upper()
    if "SYMBOL" not in f:
        raise ValueError("NSE F&O symbol column unavailable")
    names=set(f["SYMBOL"].dropna().str.strip().str.upper())
    if len(names)<50:
        raise ValueError("Incomplete NSE F&O list")
    return names


def fresh_zones(master, sector_rows, micro_df, raw, required_date):
    """Reuse the authoritative FYERS zones; reject old source dates, not formulas."""
    sectors={}
    for row in sector_rows:
        stamp=pd.to_datetime(row.get("Last source bar"),errors="coerce")
        if pd.notna(stamp) and stamp.date()>=required_date:
            sectors[row.get("Sector")]=row.get("Current zone")
    micros={}
    if micro_df.empty or not {"Micro sector","Zone"}<=set(micro_df.columns):
        return sectors,micros
    benchmark=_ohlcv_for_symbol(raw,"^CRSLDX")
    # Main dashboard may supply close-only frames; use its actual Close column.
    def close_series(symbol):
        try:
            if (symbol,"Close") in raw.columns:
                return raw[(symbol,"Close")].dropna()
            if ("Close",symbol) in raw.columns:
                return raw[("Close",symbol)].dropna()
        except (KeyError,TypeError):
            pass
        return pd.Series(dtype=float)
    benchmark_close=close_series("^CRSLDX")
    if len(benchmark_close)<64 or pd.Timestamp(benchmark_close.index[-1]).date()<required_date:
        return sectors,micros
    zones=dict(zip(micro_df["Micro sector"],micro_df["Zone"]))
    for row in master.itertuples(index=False):
        used=[]
        for ticker in str(row.Stock_Tickers).split(","):
            close=close_series(ticker.strip().upper().removesuffix(".NS")+".NS")
            if len(close)>=60:
                used.append(pd.Timestamp(close.index[-1]).date())
        if used and min(used)>=required_date and row.Microsector in zones:
            micros[row.Microsector]=zones[row.Microsector]
    return sectors,micros


def expected_intraday(now):
    start=now.normalize()+pd.Timedelta(hours=9,minutes=15)
    end=now.normalize()+pd.Timedelta(hours=15,minutes=30)
    if now.weekday()>=5 or now<start:
        return None
    minutes=min((now-start).total_seconds()/60,374)
    return start+pd.Timedelta(minutes=int(minutes//30)*30)


def run_scan(master,sector_rows,micro_df,raw,app_id,token,tf,n,ema,segment):
    now=pd.Timestamp.now(tz=IST)
    daily=history(app_id,token,"NSE:NIFTY50-INDEX","D")
    completed=aggregate_bars(daily,"Daily",now)
    completed=completed.loc[completed.End<=now]
    if completed.empty:
        raise ValueError("No completed benchmark session")
    required_date=completed.index[-1].date()
    if now.weekday()<5 and now.hour*60+now.minute>=15*60+45 and required_date!=now.date():
        raise ValueError("Current completed benchmark session unavailable (or exchange holiday)")
    sectors,micros=fresh_zones(master,sector_rows,micro_df,raw,required_date)
    if not sectors or not micros:
        raise ValueError("Fresh sector and microsector context is unavailable")
    fo=None
    try:
        fo=fno_symbols()
    except Exception:
        if segment!="All stocks":
            raise ValueError("Current NSE F&O membership unavailable; segment scan withheld")
    resolution="D" if tf in ("Daily","Weekly") else "30"
    benchmark=daily if resolution=="D" else history(app_id,token,"NSE:NIFTY50-INDEX",resolution)
    if resolution=="30":
        expected=expected_intraday(now)
        if expected is not None and benchmark.index[-1]!=expected:
            raise ValueError("Current FYERS intraday benchmark candle unavailable")
    bench=aggregate_bars(benchmark,tf,now)
    if bench.empty:
        raise ValueError("No benchmark bars")
    eligible=[]
    for row in master.itertuples(index=False):
        sz,mz=sectors.get(row.Official_Sector),micros.get(row.Microsector)
        if not ((sz in BULL_ZONES and mz in BULL_ZONES) or (sz in BEAR_ZONES and mz in BEAR_ZONES)):
            continue
        for ticker in str(row.Stock_Tickers).split(","):
            ticker=ticker.strip().upper().removesuffix(".NS")
            if not ticker:
                continue
            resolved=provider_symbol(ticker)
            membership="Unknown" if fo is None else "F&O" if resolved in fo else "Non-F&O"
            if segment!="All stocks" and segment!=membership:
                continue
            eligible.append((ticker,resolved,row.Official_Sector,sz,row.Microsector,mz,membership))
    # Do not scan ambiguous duplicate resolved instruments.
    from collections import Counter
    counts=Counter(item[1] for item in eligible)
    rows,failed=[],[]
    attempted,valid=0,0
    progress=st.progress(0,text="Scanning FYERS historical candles")
    limited=False
    for ticker,resolved,sector,sz,micro,mz,member in eligible:
        attempted+=1
        try:
            if counts[resolved]!=1:
                raise ValueError("Duplicate provider symbol")
            candles=history(app_id,token,"NSE:"+resolved+"-EQ",resolution)
            # Require the exact recent provider timestamps, not merely a last price.
            reference=benchmark.index[-min(100,len(benchmark)):]
            if candles.index[-1]!=reference[-1] or not reference.isin(candles.index).all():
                raise ValueError("Stale or incomplete recent provider history")
            bars=aggregate_bars(candles,tf,now)
            if bars.empty or bars.index[-1]!=bench.index[-1] or len(bars)<35 or (ema and len(bars)<50):
                raise ValueError("Insufficient or misaligned history")
            valid+=1
            for item in latest_signals(bars,now,n,ema,sz,mz):
                rows.append({"Stock":ticker,"Provider symbol":resolved,"Segment":member,
                             "Sector":sector,"Sector Zone":sz,"Microsector":micro,
                             "Microsector Zone":mz,**item})
        except RateLimited:
            failed.append(ticker+": rate limited")
            limited=True
            break
        except Exception as exc:
            failed.append(ticker+": "+type(exc).__name__)
        finally:
            progress.progress(attempted/max(1,len(eligible)),text=f"FYERS: {attempted}/{len(eligible)} candidates")
            # Conservative request pacing; no uncontrolled parallel API burst.
            time.sleep(.35)
    progress.empty()
    finished=pd.Timestamp.now(tz=IST)
    # A multi-minute scan spanning a candle close must be rerun, not mislabeled.
    if any((now<end<=finished) for end in bench.End):
        raise ValueError("A candle closed during the scan; refresh for a consistent snapshot")
    return pd.DataFrame(rows),failed,{"Eligible":len(eligible),"Attempted":attempted,"Valid":valid,
                                    "Rate limited":limited,"Scan time":finished.isoformat(),
                                    "Zone minimum session":str(required_date),
                                    "Benchmark candle":bench.index[-1].isoformat()}


def render_adx_dmi_scanner(master,sector_rows,micro_df,raw,app_id,token):
    st.header("ADX–DMI Scanner")
    st.caption("FYERS historical candle snapshots · ADX/DMI 14 · independent sector and microsector confirmation · no minimum ADX threshold.")
    a,b,c=st.columns(3)
    tf=a.selectbox("Timeframe",list(FRAMES),index=2,key="fyers_dmi_tf")
    n=b.selectbox("Consecutive prior candles",[3,4,5],index=2,key="fyers_dmi_n")
    segment=c.selectbox("Stock universe",["All stocks","F&O","Non-F&O"],key="fyers_dmi_segment")
    ema=st.checkbox("Enable EMA 50 filter",value=False,key="fyers_dmi_ema")
    st.caption("Rising ADX compares the previous candle. Confirmed and developing signals are separate. Developing values may change before close.")
    if not app_id or not token:
        st.warning("Connect FYERS before running the scanner.")
        return
    signature=(tf,n,ema,segment)
    if st.button("Scan / refresh FYERS candles",key="fyers_dmi_scan"):
        st.session_state.pop("fyers_dmi_result",None)
        try:
            st.session_state["fyers_dmi_result"]=(signature,run_scan(master,sector_rows,micro_df,raw,app_id,token,tf,n,ema,segment))
        except Exception as exc:
            st.warning("Scan withheld: "+str(exc)[:180] if isinstance(exc,(ValueError,RateLimited)) else "Scan unavailable: "+type(exc).__name__)
    saved=st.session_state.get("fyers_dmi_result")
    if not saved or saved[0]!=signature:
        st.info("Select settings and run a scan. No scanner history is fetched on unrelated pages.")
        return
    frame,failed,meta=saved[1]
    age=pd.Timestamp.now(tz=IST)-pd.Timestamp(meta["Scan time"])
    if age>pd.Timedelta(minutes=5):
        st.warning("Snapshot expired. Refresh before using signals.")
        return
    st.caption("FYERS snapshot, not continuous streaming · "+meta["Scan time"]+" · zone session: "+meta["Zone minimum session"])
    st.write(f"Eligible {meta['Eligible']} · attempted {meta['Attempted']} · valid {meta['Valid']}")
    if meta["Rate limited"] or failed:
        st.warning("Partial coverage: missing or rate-limited instruments are excluded. No old signals substituted.")
    if failed:
        with st.expander("Excluded instruments"):
            st.write(failed)
    palette={"Leading":"#166534","Improving":"#1d4ed8","Weakening":"#a16207","Lagging":"#b91c1c"}
    def style(data):
        colors=pd.DataFrame("",index=data.index,columns=data.columns)
        for name in ("Sector","Microsector"):
            css=data[name+" Zone"].map(lambda z: "background-color:"+palette[z]+";color:white" if z in palette else "")
            colors[name]=css
            colors[name+" Zone"]=css
        return data.style.apply(lambda _: colors,axis=None).format({col:"{:.2f}" for col in ("ADX","+DI","-DI","Close","EMA 50")},na_rep="—")
    for state in ("Confirmed","Developing"):
        st.subheader(state)
        for direction in ("Bullish","Bearish"):
            subset=frame.loc[(frame.Status==state)&(frame.Signal==direction)].sort_values(["ADX","Stock"],ascending=[False,True]) if not frame.empty else frame
            st.write(f"{direction}: {len(subset)}")
            if not subset.empty:
                st.dataframe(style(subset),use_container_width=True,hide_index=True)
                st.download_button("Download "+state+" "+direction+" CSV",subset.to_csv(index=False).encode("utf-8-sig"),
                                   f"fyers_dmi_{state.lower()}_{direction.lower()}.csv","text/csv",key="dmi_"+state+direction)
