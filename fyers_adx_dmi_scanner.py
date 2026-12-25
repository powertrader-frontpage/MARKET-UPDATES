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
# Max 100 history request starts/minute, leaving headroom under the
# published Standard Data API limit of 200/minute for other requests.
HISTORY_REQUEST_INTERVAL = 0.6


class RateLimited(Exception):
    def __init__(self, retry_after=60):
        self.retry_after = retry_after
        super().__init__("FYERS rate limit")


def retry_delay(response):
    try:
        return max(60, int(response.headers.get("Retry-After",60)))
    except (TypeError,ValueError):
        return 60


def reusable_daily_history(saved, now, resolution):
    """Reuse only complete, authenticated-session daily snapshots outside trading.
    A new session or a missing final candle always forces a provider request.
    """
    if resolution != "D" or not saved or saved[1].empty or not market_closed(now):
        return False
    if regular_session_day(now) and now.hour * 60 + now.minute >= 15 * 60 + 30:
        target = now.date()
    else:
        target = previous_regular_session(now)
    settled = pd.Timestamp(target, tz=IST) + pd.Timedelta(hours=15, minutes=45)
    return (saved[1].index[-1].date() == target
            and settled <= saved[0] <= now
            and now - saved[0] <= pd.Timedelta(days=7))


def history(app_id, token, symbol, resolution):
    """Session-local incremental cache; never use expired data on a failed request."""
    now = pd.Timestamp.now(tz=IST)
    days = 365 if resolution == "D" else 90
    # Partition history and request pacing by authenticated session.
    import hashlib
    account = hashlib.sha256((app_id+":"+token).encode()).hexdigest()
    if st.session_state.get("dmi_history_account") != account:
        st.session_state["dmi_history_account"] = account
        st.session_state["dmi_history_cache"] = {}
    cache = st.session_state["dmi_history_cache"]
    key = (symbol,resolution)
    saved = cache.get(key)
    if saved and (now-saved[0] < pd.Timedelta(seconds=90)
                  or reusable_daily_history(saved, now, resolution)):
        # Preserve the same rolling history window as a fresh provider request.
        cutoff = (now-pd.Timedelta(days=days)).date()
        return saved[1].loc[saved[1].index.date >= cutoff].copy()
    start = (now-pd.Timedelta(days=days)).date()
    if saved and not saved[1].empty:
        last = saved[1].index[-1]
        if last >= now-pd.Timedelta(days=days-7):
            start = max(start,(last-pd.Timedelta(days=3)).date())
        else:
            saved = None
    else:
        saved = None
    # Enforce conservative pacing on actual HTTP calls, not cache hits.
    elapsed = time.monotonic()-st.session_state.get("dmi_last_request",0.)
    if elapsed < HISTORY_REQUEST_INTERVAL:
        time.sleep(HISTORY_REQUEST_INTERVAL-elapsed)
    st.session_state["dmi_last_request"] = time.monotonic()
    response = requests.get(HISTORY_URL, params={
        "symbol":symbol,"resolution":resolution,"date_format":"1",
        "range_from":str(start),"range_to":str(now.date()),"cont_flag":"1"},
        headers={"Authorization":f"{app_id}:{token}"},timeout=20)
    if response.status_code==429:
        raise RateLimited(retry_delay(response))
    response.raise_for_status()
    payload=response.json()
    if payload.get("s")!="ok":
        message=str(payload.get("message","History unavailable"))
        if "limit" in message.lower() or "too many" in message.lower():
            raise RateLimited(retry_delay(response))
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
    if saved:
        # Provider revisions win; preserve earlier history in the requested window.
        f = pd.concat([saved[1], f]).sort_index(kind="stable")
        f = f[~f.index.duplicated(keep="last")]
    f = f.loc[f.index.date >= (now-pd.Timedelta(days=days)).date()]
    cache[key] = (pd.Timestamp.now(tz=IST),f.copy())
    return f


def history_with_retry(*args):
    """Bounded cooldown and retry, including the benchmark request."""
    for attempt in range(3):
        try:
            return history(*args)
        except RateLimited as exc:
            if attempt == 2 or exc.retry_after > 120:
                raise
            time.sleep(exc.retry_after)
    raise AssertionError("Unreachable")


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


# Regular-session holidays from NSE CMTR/71775, CMTR/72260 and CMTR/78111.
# Review annually and on supplementary circulars. Special sessions are not
# covered by the normal 09:15-15:30 intraday scanner.
NSE_REGULAR_HOLIDAYS = frozenset("""
2026-01-15 2026-01-26 2026-03-03 2026-03-26 2026-03-31
2026-04-03 2026-04-14 2026-05-01 2026-05-28 2026-06-26
2026-09-14 2026-10-02 2026-10-20 2026-11-10 2026-11-24 2026-12-25
2027-01-26 2027-03-10 2027-03-22 2027-03-26 2027-04-14
2027-04-15 2027-04-19 2027-05-17 2027-06-16 2027-10-29
""".split())


def regular_session_day(now):
    return now.weekday() < 5 and str(now.date()) not in NSE_REGULAR_HOLIDAYS


def previous_regular_session(now):
    day = now.normalize() - pd.Timedelta(days=1)
    while not regular_session_day(day):
        day -= pd.Timedelta(days=1)
    return day.date()


def expected_intraday(now):
    start=now.normalize()+pd.Timedelta(hours=9,minutes=15)
    end=now.normalize()+pd.Timedelta(hours=15,minutes=30)
    if not regular_session_day(now) or now<start:
        return None
    minutes=min((now-start).total_seconds()/60,374)
    return start+pd.Timedelta(minutes=int(minutes//30)*30)


def classify_universe(master,sectors,micros,fo,segment,sector_filter=True,micro_filter=True):
    eligible=[]
    counts={"Master":0,"Segment total":0,"Zone excluded":0,"Zone unavailable":0,
            "Master F&O":0,"Master Non-F&O":0,"Membership unknown":0}
    for row in master.itertuples(index=False):
        sz,mz=sectors.get(row.Official_Sector),micros.get(row.Microsector)
        for ticker in str(row.Stock_Tickers).split(","):
            ticker=ticker.strip().upper().removesuffix(".NS")
            if not ticker:
                continue
            counts["Master"]+=1
            resolved=provider_symbol(ticker)
            member="Unknown" if fo is None else "F&O" if resolved in fo else "Non-F&O"
            counts[{"F&O":"Master F&O","Non-F&O":"Master Non-F&O","Unknown":"Membership unknown"}[member]]+=1
            if segment!="All stocks" and segment!=member:
                continue
            counts["Segment total"]+=1
            if ((sector_filter and sz not in BULL_ZONES|BEAR_ZONES)
                    or (micro_filter and mz not in BULL_ZONES|BEAR_ZONES)):
                counts["Zone unavailable"]+=1
                continue
            if not (((not sector_filter or sz in BULL_ZONES) and (not micro_filter or mz in BULL_ZONES))
                    or ((not sector_filter or sz in BEAR_ZONES) and (not micro_filter or mz in BEAR_ZONES))):
                counts["Zone excluded"]+=1
                continue
            eligible.append((ticker,resolved,row.Official_Sector,sz,row.Microsector,mz,member))
    return eligible,counts


def market_closed(now):
    return not regular_session_day(now) or now.hour*60+now.minute>=15*60+30 or now.hour*60+now.minute<9*60+15


def run_scan(master,sector_rows,micro_df,raw,app_id,token,tf,ema,segment,resume=None,
             sector_filter=True,micro_filter=True):
    now=pd.Timestamp.now(tz=IST)
    if not regular_session_day(now) and tf not in ("Daily", "Weekly"):
        raise ValueError("NSE regular market closed today. Select Daily or Weekly for historical screening.")
    daily=history_with_retry(app_id,token,"NSE:NIFTY50-INDEX","D")
    completed=aggregate_bars(daily,"Daily",now)
    completed=completed.loc[completed.End<=now]
    if completed.empty:
        raise ValueError("No completed benchmark session")
    required_date=completed.index[-1].date()
    if not regular_session_day(now) and required_date < previous_regular_session(now):
        raise ValueError("Latest completed regular NSE session unavailable")
    if regular_session_day(now) and now.hour*60+now.minute>=15*60+45 and required_date!=now.date():
        raise ValueError("Current completed benchmark session unavailable (or exchange holiday)")
    sectors,micros=fresh_zones(master,sector_rows,micro_df,raw,required_date) if (sector_filter or micro_filter) else ({},{})
    if (sector_filter and not sectors) or (micro_filter and not micros):
        raise ValueError("Fresh context for an enabled rotation filter is unavailable")
    fo=None
    try:
        fo=fno_symbols()
    except Exception:
        if segment!="All stocks":
            raise ValueError("Current NSE F&O membership unavailable; segment scan withheld")
    resolution="D" if tf in ("Daily","Weekly") else "30"
    benchmark=daily if resolution=="D" else history_with_retry(app_id,token,"NSE:NIFTY50-INDEX",resolution)
    if resolution=="30":
        expected=expected_intraday(now)
        if expected is not None and benchmark.index[-1]!=expected:
            raise ValueError("Current FYERS intraday benchmark candle unavailable")
    bench=aggregate_bars(benchmark,tf,now)
    if bench.empty:
        raise ValueError("No benchmark bars")
    eligible,universe=classify_universe(master,sectors,micros,fo,segment,sector_filter,micro_filter)
    from collections import Counter
    counts=Counter(item[1] for item in eligible)
    # Resume only a closed-market scan of the exact same universe and benchmark.
    # Developing bars can change; do not combine old developing signals with new ones.
    checkpoint_key=("r2-colour-transition-v1",str(required_date),bench.index[-1].isoformat(),tuple(eligible),tf,ema,segment,sector_filter,micro_filter)
    rows,failed=[],[]
    processed,valid=0,0
    if (resume and market_closed(now) and resume.get("key")==checkpoint_key
            and resume.get("closed")):
        rows=list(resume["rows"])
        failed=list(resume["failed"])
        processed=int(resume["processed"])
        valid=int(resume["valid"])
    attempted=processed
    progress=st.progress(processed/max(1,len(eligible)),text="Scanning FYERS historical candles")
    limited=False
    for ticker,resolved,sector,sz,micro,mz,member in eligible[processed:]:
        attempted+=1
        try:
            if counts[resolved]!=1:
                raise ValueError("Duplicate provider symbol")
            candles=history_with_retry(app_id,token,"NSE:"+resolved+"-EQ",resolution)
            # Require the exact recent provider timestamps, not merely a last price.
            reference=benchmark.index[-min(100,len(benchmark)):]
            if candles.index[-1]!=reference[-1] or not reference.isin(candles.index).all():
                raise ValueError("Stale or incomplete recent provider history")
            bars=aggregate_bars(candles,tf,now)
            if bars.empty or bars.index[-1]!=bench.index[-1] or len(bars)<50:
                raise ValueError("Insufficient or misaligned history")
            valid+=1
            for item in latest_signals(bars,now,ema,sz,mz,sector_filter,micro_filter):
                rows.append({"Stock":ticker,"Provider symbol":resolved,"Segment":member,"Timeframe":tf,
                             "Sector":sector,"Sector Zone":sz,"Microsector":micro,
                             "Microsector Zone":mz,**item})
        except RateLimited as exc:
            # Do not mark the interrupted ticker processed; it is first on resume.
            limited=True
            break
        except Exception as exc:
            failed.append(ticker+": "+type(exc).__name__)
        processed+=1
        progress.progress(processed/max(1,len(eligible)),text=f"FYERS: {processed}/{len(eligible)} candidates")
    progress.empty()
    finished=pd.Timestamp.now(tz=IST)
    # A multi-minute scan spanning a candle close must be rerun, not mislabeled.
    if any((now<end<=finished) for end in bench.End):
        raise ValueError("A candle closed during the scan; refresh for a consistent snapshot")
    checkpoint={"key":checkpoint_key,"rows":rows,"failed":failed,"processed":processed,
                "valid":valid,"closed":market_closed(now) and market_closed(finished)}
    return pd.DataFrame(rows),failed,{**universe,"Eligible":len(eligible),"Attempted":attempted,
                                    "Processed":processed,"Valid":valid,"Pending":len(eligible)-processed,
                                    "Rate limited":limited,"Scan time":finished.isoformat(),
                                    "Zone minimum session":str(required_date) if (sector_filter or micro_filter) else "Not requested",
                                    "Benchmark candle":bench.index[-1].isoformat(),"Checkpoint":checkpoint}


def render_adx_dmi_controls():
    st.header("ADX–DMI Scanner")
    st.caption("FYERS historical candle snapshots · Wilder RMA (SMA-seeded) · DI length 21 · ADX smoothing 14 · R2 fresh ADX colour transition · dominant DI > ADX · default EMA 20/50 alignment · optional independent rotation filters.")
    a,c=st.columns(2)
    tf=a.selectbox("Timeframe",list(FRAMES),index=1,key="fyers_dmi_r2_tf")
    segment=c.selectbox("Stock universe",["All stocks","F&O","Non-F&O"],key="fyers_dmi_segment")
    ema=st.checkbox("Require EMA 20/50 alignment",value=True,key="fyers_dmi_r2_ema")
    zone_a,zone_b=st.columns(2)
    sector_filter=zone_a.checkbox("Enable sector zone filter",value=False,key="fyers_dmi_sector_filter")
    micro_filter=zone_b.checkbox("Enable microsector zone filter",value=False,key="fyers_dmi_micro_filter")
    st.caption("Enabled filters require Leading/Improving for bullish and Weakening/Lagging for bearish. Disabled filters do not exclude stocks. Rotation data is loaded only when required; unloaded zones are shown as unavailable.")
    st.caption("Daily history is reused within the authenticated session when the market is closed and the latest settled candle is verified. Initial scans still fetch each stock from FYERS.")
    st.caption("Bullish: light green/orange → dark green, +DI > -DI and ADX. Bearish: light red/orange → dark red, -DI > +DI and ADX. Both require ADX > 20 and rising. Only confirmed candles qualify.")
    st.caption("Intraday strategy: next-week ATM PE/CE; exit on first confirmed colour change or 15:25 IST, whichever is earlier. No overnight holding. Entry screener only: no position tracking, orders or automatic exits.")
    return tf, ema, segment, sector_filter, micro_filter


def render_adx_dmi_scanner(master,sector_rows,micro_df,raw,app_id,token,settings=None):
    tf, ema, segment, sector_filter, micro_filter = settings if settings is not None else render_adx_dmi_controls()
    if not app_id or not token:
        st.warning("Connect FYERS before running the scanner.")
        return
    if not regular_session_day(pd.Timestamp.now(tz=IST)):
        st.info("NSE regular market closed today. Daily/Weekly scans use historical completed candles; intraday entries are unavailable.")
    signature=("di21-adx14-r2-colour-v1",tf,ema,segment,sector_filter,micro_filter)
    previous=st.session_state.get("fyers_dmi_result")
    prior_meta=previous[1][2] if previous and previous[0]==signature else {}
    can_resume=bool(prior_meta.get("Pending") and prior_meta.get("Checkpoint",{}).get("closed"))
    scan=st.button("Scan / refresh FYERS candles",key="fyers_dmi_scan")
    resume=st.button("Resume unfinished scan",key="fyers_dmi_resume") if can_resume else False
    if scan or resume:
        st.session_state.pop("fyers_dmi_result",None)
        try:
            st.session_state["fyers_dmi_result"]=(signature,run_scan(master,sector_rows,micro_df,raw,app_id,token,tf,ema,segment,prior_meta.get("Checkpoint") if resume else None,sector_filter,micro_filter))
        except Exception as exc:
            if resume:
                st.session_state["fyers_dmi_result"]=previous
            st.warning("Scan withheld: "+str(exc)[:180] if isinstance(exc,(ValueError,RateLimited)) else "Scan unavailable: "+type(exc).__name__)
    saved=st.session_state.get("fyers_dmi_result")
    if not saved or saved[0]!=signature:
        st.info("Select settings and run a scan. No scanner history is fetched on unrelated pages.")
        return
    frame,failed,meta=saved[1]
    age=pd.Timestamp.now(tz=IST)-pd.Timestamp(meta["Scan time"])
    if "Checkpoint" not in meta:
        st.info("Run a fresh scan to initialize the improved coverage tracking.")
        return
    now=pd.Timestamp.now(tz=IST)
    if age>pd.Timedelta(minutes=5) and not (meta["Checkpoint"].get("closed") and market_closed(now) and pd.Timestamp(meta["Scan time"]).date()==now.date()):
        st.warning("Snapshot expired. Refresh before using signals.")
        return
    st.caption("FYERS snapshot, not continuous streaming · "+meta["Scan time"]+" · benchmark candle: "+meta["Benchmark candle"]+" · zone session: "+meta["Zone minimum session"])
    st.caption(f"FYERS master: {meta['Master']} · F&O: {meta['Master F&O']} · Non-F&O: {meta['Master Non-F&O']} · membership unknown: {meta['Membership unknown']}")
    st.write(f"Selected universe {meta['Segment total']} · zone mismatch {meta['Zone excluded']} · zone unavailable {meta['Zone unavailable']} · eligible {meta['Eligible']}")
    st.write(f"Attempted {meta['Attempted']} · successfully scanned {meta['Valid']} · failed {len(failed)} · pending {meta['Pending']}")
    partial=meta["Valid"]!=meta["Eligible"]
    if partial:
        st.warning("INCOMPLETE SCAN — counts below are only for successfully scanned instruments. Zero signals does not mean zero opportunities in the full universe.")
    if meta["Rate limited"]:
        st.info("FYERS rate limit remained after automatic cooldown and retries. Resume the unfinished scan when available; closed-market progress is retained for this session.")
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
        adx_palette={"Dark green":"#166534","Light green":"#86efac","Dark red":"#8b0000","Light red":"#fca5a5","Orange":"#f59e0b"}
        for name in ("ADX Colour","Previous ADX Colour"):
            colors[name]=data[name].map(lambda z: "background-color:"+adx_palette[z]+";color:"+("white" if z.startswith("Dark") else "#111827") if z in adx_palette else "")
        return data.style.apply(lambda _: colors,axis=None).format({col:"{:.2f}" for col in ("ADX","+DI","-DI","Close","EMA 20","EMA 50","Previous ADX","Previous +DI","Previous -DI","Candle Open","Candle High","Candle Low")},na_rep="—")
    for state in ("Confirmed",):
        st.subheader(state)
        for direction in ("Bullish","Bearish"):
            subset=frame.loc[(frame.Status==state)&(frame.Signal==direction)].sort_values(["ADX","Stock"],ascending=[False,True]) if not frame.empty else frame
            st.write(f"{direction}: {len(subset)}"+(" (partial coverage)" if partial else ""))
            if not subset.empty:
                # Keep colour-transition evidence next to current ADX; raw precision remains in CSV.
                cols=list(subset.columns)
                cols.remove("Previous ADX")
                cols.insert(cols.index("ADX")+1,"Previous ADX")
                for name in ("Previous ADX Colour","ADX Colour"):
                    cols.remove(name)
                    cols.insert(cols.index("Previous ADX")+1,name)
                subset=subset.loc[:,cols]
                st.dataframe(style(subset),use_container_width=True,hide_index=True)
                st.download_button("Download "+state+" "+direction+" CSV",subset.to_csv(index=False).encode("utf-8-sig"),
                                   f"fyers_dmi_{state.lower()}_{direction.lower()}.csv","text/csv",key="dmi_"+state+direction)
