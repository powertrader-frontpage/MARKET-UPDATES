"""Independent ADX/DMI signal engine. No provider or UI dependencies."""
import numpy as np
import pandas as pd

IST = "Asia/Kolkata"
BULL_ZONES = {"Leading", "Improving"}
BEAR_ZONES = {"Weakening", "Lagging"}
FRAMES = {"30 min": 30, "1 hour": 60, "2 hours": 120, "4 hours": 240,
          "Daily": None, "Weekly": None}


def wilder_rma(series, length):
    """Standard Wilder average: SMA seed followed by recursive 1/N smoothing."""
    if length < 1:
        raise ValueError("Wilder length must be positive")
    source = series.to_numpy(dtype=float)
    output = np.full(len(source), np.nan)
    seed_count = 0
    seed_sum = 0.
    average = np.nan
    for i, value in enumerate(source):
        if np.isfinite(value):
            if seed_count < length:
                seed_sum += value
                seed_count += 1
                if seed_count == length:
                    average = seed_sum / length
            else:
                average += (value - average) / length
        output[i] = average
    return pd.Series(output, index=series.index, name=series.name)


def indicators(bars, period=21, smoothing=14):
    """Independent standard Wilder DMI (21) and ADX (14) calculations."""
    high, low, close = (bars[c].astype(float) for c in ("High", "Low", "Close"))
    up = high.diff()
    down = -low.diff()
    # True range and directional movement require an actual previous candle.
    tr = pd.concat([high-low, (high-close.shift()).abs(),
                    (low-close.shift()).abs()], axis=1).max(axis=1, skipna=False)
    prior = up.notna() & down.notna()
    pos_dm = up.where((up > down) & (up > 0), 0.).where(prior)
    neg_dm = down.where((down > up) & (down > 0), 0.).where(prior)
    atr = wilder_rma(tr, period).replace(0, np.nan)
    plus = (100 * wilder_rma(pos_dm, period) / atr).ffill()
    minus = (100 * wilder_rma(neg_dm, period) / atr).ffill()
    total = plus + minus
    # Equal zero DI values have zero directional index, not a missing DX.
    dx = 100 * (plus-minus).abs() / total.mask(total == 0, 1.)
    adx = wilder_rma(dx, smoothing)
    return pd.DataFrame({"ADX": adx, "+DI": plus, "-DI": minus, "Close": close,
                         "EMA 20": close.ewm(span=20, adjust=False, min_periods=20).mean(),
                         "EMA 50": close.ewm(span=50, adjust=False, min_periods=50).mean()})

def signals(values, ema=False, sector_zone="", micro_zone="",
            sector_filter=True, micro_filter=True):
    a, p, m = (values[c] for c in ("ADX","+DI","-DI"))
    valid = np.isfinite(values[["ADX","+DI","-DI","Close"]]).all(axis=1)
    previous_adx = a.shift(1)
    # Fresh crossover of the horizontal ADX level; no opposite-DI crossover or streak.
    cross = np.isfinite(previous_adx) & (previous_adx <= 20) & (a > 20)
    def qualified(opposite, dominant, zones, bullish):
        result = valid & cross & (dominant > a) & (dominant > opposite)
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


def latest_signals(bars, now, ema, sector, micro,
                   sector_filter=True, micro_filter=True):
    """Latest completed and latest developing bar only, never historical repeats."""
    if len(bars) < 50:
        return []
    vals = indicators(bars)
    flags = signals(vals, ema, sector, micro, sector_filter, micro_filter)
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
                previous = vals.shift(1).loc[stamp]
                item.update({"Previous ADX": previous["ADX"], "Previous +DI": previous["+DI"],
                             "Previous -DI": previous["-DI"],
                             "Candle Open": bars.loc[stamp,"Open"],
                             "Candle High": bars.loc[stamp,"High"],
                             "Candle Low": bars.loc[stamp,"Low"],
                             "History bars": int(bars.index.get_loc(stamp))+1})
                item.update({"Signal":direction,"Status":state,"Candle":stamp.isoformat(),
                             "Candle end":bars.loc[stamp,"End"].isoformat()})
                result.append(item)
    return result
