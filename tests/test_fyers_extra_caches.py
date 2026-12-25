import ast
from pathlib import Path
from unittest.mock import Mock

import streamlit as st

APP = Path(__file__).resolve().parents[1] / "app.py"
TREE = ast.parse(APP.read_text(encoding="utf-8"))


def test_options_cache_keeps_accounts_expiries_and_strike_counts_separate():
    names = {"_FyersOptionChainUnavailable", "_cached_fyers_option_chain", "fyers_option_chain"}
    nodes = [n for n in TREE.body if getattr(n, "name", "") in names]
    data = {"optionsChain": [{"strike": 20000}]}
    provider = Mock(return_value=(data, None))
    env = dict(st=st, _fetch_fyers_option_chain=provider)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(APP), "exec"), env)
    env["_cached_fyers_option_chain"].clear()
    fn = env["fyers_option_chain"]
    try:
        assert fn("app-A", "token-A", "NIFTY") == (data, None)
        assert fn("app-A", "token-A", "NIFTY") == (data, None)
        provider.assert_called_once_with("app-A", "token-A", "NIFTY", 10, "")
        fn("app-A", "token-B", "NIFTY")
        fn("app-A", "token-A", "NIFTY", expiry_timestamp="next")
        fn("app-A", "token-A", "NIFTY", strikecount=15)
        fn("app-B", "token-A", "NIFTY")
        assert provider.call_count == 5

        provider.return_value = ({}, "temporarily unavailable")
        assert fn("app-A", "token-A", "BANKNIFTY") == ({}, "temporarily unavailable")
        provider.return_value = (data, None)
        assert fn("app-A", "token-A", "BANKNIFTY") == (data, None)
        assert provider.call_count == 7
    finally:
        env["_cached_fyers_option_chain"].clear()


def test_snapshot_loads_only_headline_requests_on_initial_run():
    main, = [n for n in TREE.body if isinstance(n, ast.If)
             and any(isinstance(b, ast.AnnAssign) and ast.unparse(b.target) == "market_data" for b in n.body)]
    names, = [n for n in TREE.body if isinstance(n, ast.Assign)
              and ast.unparse(n.targets[0]) == "HEADLINE_NAMES"]
    wanted = ast.literal_eval(names.value)
    assert len(wanted) == 5 and "INFY" not in wanted
    loop, = [n for n in ast.walk(main.body[2]) if isinstance(n, ast.For)]
    assert ast.unparse(loop.iter) == "HEADLINE_NAMES"
    regime, = [n for n in ast.walk(TREE) if isinstance(n, ast.If)
               and ast.unparse(n.test) == "overview_regime_name in market_data"]
    assert "INDEXES.get(overview_regime_name, overview_regime_name + '.NS')" in ast.unparse(regime)
