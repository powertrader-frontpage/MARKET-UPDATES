"""Price-only aliases must not rewrite master keys or reuse the wrong issuer's prices."""
from unittest.mock import patch

import pandas as pd
import pytest

import fyers_relative_strength_weinstein as rs
from fyers_rs_provider_symbols import RS_PRICE_ALIASES, provider_symbol, provider_tickers


def test_actual_universe_resolves_to_450_unique_provider_tickers():
    u = rs._fyers_universe()
    mapped = provider_tickers(tuple(u["Ticker"]))
    assert len(mapped) == len(set(mapped.values())) == 450
    assert len({isin for _, isin in RS_PRICE_ALIASES.values()}) == len(RS_PRICE_ALIASES) == 9
    assert u["Sector"].nunique() == 12 and u["Microsector"].nunique() == 93
    for master, (exchange, isin) in RS_PRICE_ALIASES.items():
        assert master in set(u["Symbol"])
        assert exchange not in set(u["Symbol"])
        assert provider_symbol(master) == exchange
        assert mapped[master + ".NS"] == exchange + ".NS"
        assert len(isin) == 12
    assert mapped["GFL.NS"] == "GFL.NS" and mapped["FLUOROCHEM.NS"] == "FLUOROCHEM.NS"


def test_collision_stops_fetch_instead_of_counting_one_company_twice():
    with pytest.raises(ValueError, match="Duplicate resolved NSE symbols"):
        provider_tickers(("LTIM.NS", "LTM.NS"))


def test_yahoo_routes_current_symbol_but_returns_historical_key_without_old_cache():
    ticker = "LTIM.NS"
    current = "LTM.NS"
    idx = pd.date_range("2026-12-15", periods=3)
    latest = pd.DataFrame({"Close":[100., 101., 102.], "Adj Close":[100., 101., 102.],
                           "High":[101., 102., 103.], "Low":[99., 100., 101.],
                           "Volume":[10., 20., 30.]}, index=idx)
    stale = latest.assign(Close=1.)
    state = {"frames": {ticker: stale}}
    with patch.object(rs.yf, "download", return_value=pd.concat({current:latest},axis=1)) as feed, patch.object(rs, "_fyers_history_state", return_value=state):
        close, high, low, volume = rs._daily_ohlc.__wrapped__((ticker,))
    assert feed.call_args.kwargs["tickers"] == [current]
    assert list(close.columns) == list(high.columns) == list(low.columns) == list(volume.columns) == [ticker]
    assert list(close[ticker]) == [100.,101.,102.]


def test_fyers_uses_current_nse_symbol_with_existing_validation_gate():
    old = "ICICIPRULI.NS"
    current = "ICICILIFE.NS"
    idx = pd.date_range(end=pd.Timestamp.now(tz="Asia/Kolkata").normalize().tz_localize(None), periods=220)
    prices = pd.DataFrame({"Close":100., "Adj Close":100., "High":102., "Low":98., "Volume":1000.}, index=idx)
    candles = [[int(d.tz_localize("Asia/Kolkata").timestamp()),99.,102.,98.,100.,1000.] for d in idx]
    state = {"frames": {}, "cursor": 0}
    with patch.object(rs.yf, "download", return_value=pd.concat({current:prices},axis=1)), patch.object(rs, "_fyers_history_state", return_value=state), patch.object(rs.requests, "get") as req, patch.object(rs.time_module, "sleep"):
        req.return_value.status_code = 200
        req.return_value.ok = True
        req.return_value.json.return_value = {"s":"ok","candles":candles}
        close, *_ = rs._daily_ohlc.__wrapped__((old,), "test-app", "test-token")
    assert [c.kwargs["params"]["symbol"] for c in req.call_args_list] == ["NSE:ICICILIFE-EQ"] * 2
    assert current in state["frames"] and old not in state["frames"]
    assert list(close) == [old] and len(close[old].dropna()) == 220
