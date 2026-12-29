"""Candidate SMI 15/5/5 and Wilder DMI 21/14. Kite parity not yet established."""
import numpy as np
import pandas as pd
from smi_dmi_confirmation import Reading, fresh_alignment


def _ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def _rma(s, n):
    out = np.full(len(s), np.nan)
    seed = []
    avg = np.nan
    for i, x in enumerate(s.to_numpy(dtype=float)):
        if not np.isfinite(x):
            seed.clear()
            avg = np.nan
            continue
        if np.isnan(avg):
            seed.append(x)
            if len(seed) == n:
                avg = float(np.mean(seed))
        else:
            avg += (x - avg) / n
        out[i] = avg
    return pd.Series(out, index=s.index)


def indicators(bars):
    """Input must be ordered, unique, contiguous, validated completed OHLC bars."""
    if not bars.index.is_monotonic_increasing or not bars.index.is_unique:
        raise ValueError('Bars must be unique and chronological')
    f = bars[['High', 'Low', 'Close']].apply(pd.to_numeric, errors='coerce')
    h, l, c = f.High, f.Low, f.Close
    if not np.isfinite(f.to_numpy()).all() or not ((h >= c) & (c >= l) & (l > 0)).all():
        raise ValueError('Invalid OHLC')
    hh, ll = h.rolling(15).max(), l.rolling(15).min()
    k = 100 * _ema(_ema(c - (hh + ll)/2, 5), 5) / _ema(_ema((hh - ll)/2, 5), 5).replace(0, np.nan)
    d = _ema(k, 5)
    up, down = h.diff(), -l.diff()
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1, skipna=False)
    plus_dm = up.where((up>down)&(up>0), 0.).where(up.notna())
    minus_dm = down.where((down>up)&(down>0), 0.).where(down.notna())
    atr = _rma(tr, 21).replace(0, np.nan)
    p, m = 100*_rma(plus_dm,21)/atr, 100*_rma(minus_dm,21)/atr
    dx = 100*(p-m).abs()/(p+m).mask((p+m)==0, 1.)
    a = _rma(dx,14)
    return pd.DataFrame({'k':k, 'd':d, 'plus_di':p, 'minus_di':m, 'adx':a}, index=f.index)


def latest_event(bars, *, closed, history_verified):
    """No event on unverified coverage; caller checks calendar, freshness and close."""
    if not closed or not history_verified or len(bars) < 35:
        return None
    values = indicators(bars)
    return fresh_alignment(Reading(**values.iloc[-2].to_dict()), Reading(**values.iloc[-1].to_dict()), closed=True)
