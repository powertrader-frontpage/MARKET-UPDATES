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

def adx_colours(values):
    """ADX colour states; unknown warm-up states never trigger."""
    a, p, m = (values[c] for c in ("ADX", "+DI", "-DI"))
    valid = np.isfinite(values[["ADX", "+DI", "-DI"]]).all(axis=1)
    rising = a > a.shift(1)
    colour = pd.Series("Unknown", index=values.index, dtype=object)
    colour.loc[valid & (a <= 20)] = "Orange"
    trend = valid & np.isfinite(a.shift(1)) & (a > 20)
    colour.loc[trend & (p >= m) & rising] = "Dark green"
    colour.loc[trend & (p >= m) & ~rising] = "Light green"
    colour.loc[trend & (m > p) & rising] = "Dark red"
    colour.loc[trend & (m > p) & ~rising] = "Light red"
    return colour


def signals(values, ema=True, sector_zone="", micro_zone="",
            sector_filter=True, micro_filter=True):
    """R2 colour transition, dominant DI > ADX, default EMA 20/50 alignment."""
    a, p, m = (values[c] for c in ("ADX", "+DI", "-DI"))
    valid = np.isfinite(values[["ADX", "+DI", "-DI", "Close"]]).all(axis=1)
    colour = adx_colours(values)
    previous = colour.shift(1)

    def qualified(opposite, dominant, zones, bullish):
        dark = "Dark green" if bullish else "Dark red"
        light = "Light green" if bullish else "Light red"
        result = valid & (colour == dark) & previous.isin([light, "Orange"])
        result &= (a > 20) & (a > a.shift(1)) & (dominant > a) & (dominant > opposite)
        if ema:
            aligned = (values["EMA 20"] > values["EMA 50"] if bullish else values["EMA 20"] < values["EMA 50"])
            result &= aligned & np.isfinite(values[["EMA 20", "EMA 50"]]).all(axis=1)
        if (sector_filter and sector_zone not in zones) or (micro_filter and micro_zone not in zones):
            result &= False
        return result.fillna(False)

    return pd.DataFrame({"Bullish": qualified(m, p, BULL_ZONES, True),
                         "Bearish": qualified(p, m, BEAR_ZONES, False)})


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
    """Latest completed candle only; no developing signals."""
    if len(bars) < 50:
        return []
    vals = indicators(bars)
    flags = signals(vals, ema, sector, micro, sector_filter, micro_filter)
    closed = bars["End"] <= now
    indexes = []
    if closed.any():
        indexes.append((bars.index[closed][-1], "Confirmed"))
    colours = adx_colours(vals)
    result = []
    for stamp, state in indexes:
        end = bars.loc[stamp, "End"]
        if (stamp.hour or stamp.minute) and end.hour * 60 + end.minute >= 15 * 60 + 25:
            continue
        for direction in ("Bullish","Bearish"):
            if flags.loc[stamp,direction]:
                item = vals.loc[stamp].to_dict()
                previous = vals.shift(1).loc[stamp]
                item.update({"ADX Colour": colours.loc[stamp],
                             "Previous ADX Colour": colours.shift(1).loc[stamp],
                             "Previous ADX": previous["ADX"], "Previous +DI": previous["+DI"],
                             "Previous -DI": previous["-DI"],
                             "Candle Open": bars.loc[stamp,"Open"],
                             "Candle High": bars.loc[stamp,"High"],
                             "Candle Low": bars.loc[stamp,"Low"],
                             "History bars": int(bars.index.get_loc(stamp))+1})
                item.update({"Signal":direction,"Status":state,"Candle":stamp.isoformat(),
                             "Candle end":bars.loc[stamp,"End"].isoformat()})
                result.append(item)
    return result
