"""Independent ADX/DMI signal engine. No provider or UI dependencies."""
import numpy as np
import pandas as pd

IST = "Asia/Kolkata"
BULL_ZONES = {"Leading", "Improving"}
BEAR_ZONES = {"Weakening", "Lagging"}
FRAMES = {"30 min": 30, "1 hour": 60, "2 hours": 120, "4 hours": 240,
          "Daily": None, "Weekly": None}


def indicators(bars, period=21, smoothing=14):
    """DI length 21 and ADX smoothing 14, using the existing FYERS EWM convention."""
    high, low, close = (bars[c].astype(float) for c in ("High", "Low", "Close"))
    up, down = high.diff(), -low.diff()
    tr = pd.concat([high-low, (high-close.shift()).abs(), (low-close.shift()).abs()], axis=1).max(axis=1)
    def smooth(s, length=period):
        return s.ewm(alpha=1/length, adjust=False, min_periods=length).mean()
    atr = smooth(tr).replace(0, np.nan)
    plus = 100*smooth(pd.Series(np.where((up>down)&(up>0), up, 0.), index=bars.index))/atr
    minus = 100*smooth(pd.Series(np.where((down>up)&(down>0), down, 0.), index=bars.index))/atr
    adx = smooth(100*(plus-minus).abs()/(plus+minus).replace(0, np.nan), smoothing)
    return pd.DataFrame({"ADX": adx, "+DI": plus, "-DI": minus, "Close": close,
                         "EMA 20": close.ewm(span=20, adjust=False, min_periods=20).mean(),
                         "EMA 50": close.ewm(span=50, adjust=False, min_periods=50).mean()})


def signals(values, lookback=3, ema=False, sector_zone="", micro_zone="",
            sector_filter=True, micro_filter=True):
    if lookback != 3:
        raise ValueError("lookback is fixed at 3 preceding candles")
    a, p, m = (values[c] for c in ("ADX","+DI","-DI"))
    valid = np.isfinite(values[["ADX","+DI","-DI","Close"]]).all(axis=1)
    rising = a > a.shift(1)
    def qualified(opposite, dominant, zones, bullish):
        prior = (valid & (a < opposite)).shift(1, fill_value=False)
        prior = prior.rolling(lookback, min_periods=lookback).sum().eq(lookback)
        result = valid & prior & rising & (a > 20) & (a > opposite) & (dominant > a) & (dominant > opposite)
        aligned = (values["EMA 20"] > values["EMA 50"] if bullish else values["EMA 20"] < values["EMA 50"])
        result &= aligned & np.isfinite(values[["EMA 20", "EMA 50"]]).all(axis=1)
        if (sector_filter and sector_zone not in zones) or (micro_filter and micro_zone not in zones):
            result &= False
        if ema:
            result &= (values["Close"] > values["EMA 50"] if bullish else values["Close"] < values["EMA 50"])
        return result.fillna(False)
    return pd.DataFrame({"Bullish": qualified(m,p,BULL_ZONES,True),
                         "Bearish": qualified(p,m,BEAR_ZONES,False)})


def aggregate_bars(raw, timeframe, now):
    """FYERS timestamps are bar starts; aggregate 30m bars by NSE session.
    The final session bar can be shorter. Never aggregate across sessions."""
    if raw.empty:
        return raw.copy()
    now = pd.Timestamp(now).tz_convert(IST)
    f = raw.copy().sort_index()
    f = f[~f.index.duplicated(keep="last")]
    f = f.loc[f.index <= now]
    if f.empty:
        return f
    cols = {"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}
    if timeframe in ("Daily","Weekly"):
        f.index = f.index.normalize()
        if timeframe == "Daily":
            f["End"] = f.index + pd.Timedelta(hours=15,minutes=30)
            return f
        # Friday close, conservatively leave holiday-shortened weeks developing
        # until Friday close; index is the Monday of the trading week.
        keys = f.index.normalize()-pd.to_timedelta(f.index.weekday,unit="D")
        out = f.groupby(keys).agg(cols)
        out["End"] = out.index + pd.Timedelta(days=4,hours=15,minutes=30)
        return out
    minutes = FRAMES[timeframe]
    start = f.index.normalize()+pd.Timedelta(hours=9,minutes=15)
    elapsed = (f.index-start).total_seconds()/60
    f = f.loc[(elapsed>=0)&(elapsed<375)].copy()
    if f.empty:
        return f
    start = f.index.normalize()+pd.Timedelta(hours=9,minutes=15)
    elapsed = (f.index-start).total_seconds()/60
    keys = start+pd.to_timedelta((elapsed//minutes)*minutes,unit="m")
    out = f.groupby(keys).agg(cols)
    close = out.index.normalize()+pd.Timedelta(hours=15,minutes=30)
    end = out.index+pd.Timedelta(minutes=minutes)
    out["End"] = end.where(end<=close,close)
    return out


def latest_signals(bars, now, lookback, ema, sector, micro,
                   sector_filter=True, micro_filter=True):
    """Latest completed and latest developing bar only, never historical repeats."""
    if len(bars) < 50:
        return []
    vals = indicators(bars)
    flags = signals(vals, lookback, ema, sector, micro, sector_filter, micro_filter)
    closed = bars["End"] <= now
    indexes = []
    if closed.any():
        indexes.append((bars.index[closed][-1], "Confirmed"))
    if not closed.iloc[-1]:
        indexes.append((bars.index[-1], "Developing"))
    result = []
    for stamp, state in indexes:
        for direction in ("Bullish","Bearish"):
            if flags.loc[stamp,direction]:
                item = vals.loc[stamp].to_dict()
                item.update({"Signal":direction,"Status":state,"Candle":stamp.isoformat(),
                             "Candle end":bars.loc[stamp,"End"].isoformat()})
                result.append(item)
    return result
