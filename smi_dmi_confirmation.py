"""Pure closed-candle SMI/DMI alignment edge, independent of brokers and UI."""
from dataclasses import dataclass
from math import isfinite

TIMEFRAMES = ('5m', '15m', '30m', '1h', '2h', '4h', '1D', '1W', '1M')
SMI_SETTINGS = (15, 5, 5)
DMI_SETTINGS = (21, 14)

@dataclass(frozen=True)
class Reading:
    k: float
    d: float
    plus_di: float
    minus_di: float
    adx: float | None = None


def _valid(*values):
    return all(v is not None and isfinite(v) for v in values)


def fresh_alignment(previous: Reading, current: Reading, *, closed: bool):
    """Return event details or None; caller must supply adjacent verified bars.

    ADX is informational only. Delivery deduplication and calendar validation
    belong to the calling worker, not this stateless detector.
    """
    if not closed or not all(_valid(r.k, r.d, r.plus_di, r.minus_di)
                             for r in (previous, current)):
        return None
    for direction, sign in (('BUY', 1), ('SELL', -1)):
        smi = sign * (current.k - current.d) > 0
        dmi = sign * (current.plus_di - current.minus_di) > 0
        old_smi = sign * (previous.k - previous.d) > 0
        old_dmi = sign * (previous.plus_di - previous.minus_di) > 0
        if smi and dmi and not (old_smi and old_dmi):
            trigger = 'Both' if not old_smi and not old_dmi else 'SMI' if not old_smi else 'DMI'
            slope = 'Unknown'
            if _valid(previous.adx, current.adx):
                slope = ('Rising' if current.adx > previous.adx else
                         'Falling' if current.adx < previous.adx else 'Flat')
            return {'direction': direction, 'trigger': trigger, 'adx_slope': slope,
                    'k': current.k, 'd': current.d, 'plus_di': current.plus_di,
                    'minus_di': current.minus_di,
                    'adx': current.adx if _valid(current.adx) else None}
    return None
