"""Offline coverage of the standalone scanner navigation and its shared data."""
import ast
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1] / "app.py"
TREE = ast.parse(APP.read_text(encoding="utf-8"))
ROTATION, = [
    n for n in TREE.body if isinstance(n, ast.If)
    and "Sector Rotation" in ast.unparse(n.test)
    and "RSI + ADX Scanner" in ast.unparse(n.test)
]
SCANNER, = [
    n for n in TREE.body if isinstance(n, ast.If)
    and ast.unparse(n.test).startswith("active_page == 'RSI + ADX Scanner'")
]
HANDLER = compile(ast.Module(body=[ROTATION, SCANNER], type_ignores=[]), str(APP), "exec")


def _market_fixture(page):
    idx = pd.date_range("2025-01-01", periods=135, freq="B")
    base = 100 * 1.001 ** np.arange(len(idx))
    up = 100 * 1.007 ** np.arange(len(idx))
    down = 100 * .995 ** np.arange(len(idx))
    prices = pd.DataFrame({
        (ticker, field): values * scale
        for ticker, values in {"A.NS": up, "B.NS": down, "^CRSLDX": base}.items()
        for field, scale in {"Close": 1, "High": 1.01, "Low": .99}.items()
    }, index=idx)
    history = {
        "UP": pd.DataFrame({"Date": idx, "Close": up}),
        "DOWN": pd.DataFrame({"Date": idx, "Close": down}),
    }
    st = SimpleNamespace(
        session_state={}, spinner=Mock(return_value=nullcontext()),
        button=Mock(return_value=False), expander=Mock(), container=Mock(),
        warning=Mock(), error=Mock(),
    )
    confirmation = {"MFI 14": np.nan, "Volume vs 20D avg": np.nan,
                    "Flow signal": "Unavailable", "Volume signal": "Unavailable"}
    return dict(
        active_page=page, load_rotation_analytics=False, period="6mo",
        st=st, pd=pd, np=np, nullcontext=nullcontext,
        INDEXES={"NIFTY 50": "^NSEI"}, SECTOR_TICKERS={"Up": "UP", "Down": "DOWN"},
        FYERS_MASTER=pd.DataFrame(),
        MICRO_SECTORS={"Up subgroup": ("Up", ["A.NS"]), "Down subgroup": ("Down", ["B.NS"])},
        get_main_index_history=Mock(return_value=(pd.DataFrame({"Date": idx, "Close": base}), None)),
        get_history=Mock(side_effect=lambda ticker, *_: (history[ticker], None)),
        _shared_adjusted_daily_download=Mock(return_value=prices),
        _weekly_200_download=Mock(side_effect=AssertionError("weekly fetch on standalone path")),
        _weekly_200_metrics=lambda *_: np.nan, _weekly_200_status=lambda *_: "Unavailable",
        _mfi_volume_confirmation=lambda *_: confirmation,
        _breadth_metrics_from_closes=lambda *_: {},
        _zone_streak_details=lambda *_: (1, None),
    )


def test_standalone_scanner_uses_daily_zones_without_rendering_rotation_details():
    env = _market_fixture("RSI + ADX Scanner")
    scanner = Mock()
    with patch.dict(sys.modules, {"rsi_adx_strength_scanner": SimpleNamespace(render_rsi_adx_strength_scanner=scanner)}):
        exec(HANDLER, env)
    env["st"].error.assert_not_called()
    env["st"].expander.assert_not_called()
    env["st"].container.assert_not_called()
    env["_weekly_200_download"].assert_not_called()
    env["_shared_adjusted_daily_download"].assert_called_once_with(("A.NS", "B.NS", "^CRSLDX"))
    env["get_main_index_history"].assert_called_once()
    assert env["get_history"].call_count == 2
    scanner.assert_called_once()
    raw, master, sector_zones, micro_zones = scanner.call_args.args
    assert raw is env["micro_raw"]
    assert master is env["FYERS_MASTER"]
    assert sector_zones == {"Up": "Leading", "Down": "Lagging"}
    assert micro_zones == {"Up subgroup": "Leading", "Down subgroup": "Lagging"}
    assert "fyers_selection_buy" not in env["st"].session_state


def test_default_overview_and_unrelated_page_do_not_load_scanner_dependencies():
    for page in ("Main Dashboard", "News Intelligence", "1-Hour Strength Screener"):
        env = _market_fixture(page)
        exec(HANDLER, env)
        env["get_main_index_history"].assert_not_called()
        env["get_history"].assert_not_called()
        env["_weekly_200_download"].assert_not_called()
        env["_shared_adjusted_daily_download"].assert_not_called()


def test_hourly_screener_is_imported_only_on_its_page():
    assert not any(isinstance(n, ast.ImportFrom) and n.module == "hourly_strength_screener" for n in TREE.body)
    handler, = [n for n in TREE.body if isinstance(n, ast.If)
                and ast.unparse(n.test) == "active_page == '1-Hour Strength Screener'"]
    assert any(isinstance(n, ast.ImportFrom) and n.module == "hourly_strength_screener" for n in handler.body)


def test_leadership_and_research_render_only_selected_submodule():
    from copy import deepcopy

    cases = [
        ("Sector Leadership & Heatmap", "_leadership_view",
         ["Leader rankings", "Breadth intelligence", "NIFTY 50 heatmap"]),
        ("Research Tools", "_research_view",
         ["Regime & trend strength", "Options analytics", "Liquidity sweeps", "Turnaround stocks"]),
    ]
    for page, choice, labels in cases:
        node, = [n for n in TREE.body if isinstance(n, ast.If)
                 and ast.unparse(n.test) == f"active_page == {page!r}"]
        routed = deepcopy(node)
        branch, = [n for n in routed.body if isinstance(n, ast.If)
                   and ast.unparse(n.test).startswith(choice + " == ")]
        seen = []
        for label in labels:
            assert ast.unparse(branch.test) == f"{choice} == {label!r}"
            # Keep the real selection and conditions; substitute each heavyweight body.
            branch.body = ast.parse(f"seen.append({label!r})").body
            branch = branch.orelse[0] if branch.orelse else None
        assert branch is None
        handler = compile(ast.fix_missing_locations(ast.Module(body=[routed], type_ignores=[])), str(APP), "exec")
        for candidate in [None, *labels]:
            seen.clear()
            st = SimpleNamespace(segmented_control=Mock(return_value=candidate))
            exec(handler, dict(active_page=page, st=st, seen=seen))
            assert seen == [candidate or labels[0]]


def test_fyers_screener_and_snapshot_imports_are_not_global():
    root_imports = {
        n.module for n in TREE.body if isinstance(n, ast.ImportFrom)
    } | {
        alias.name for n in TREE.body if isinstance(n, ast.Import) for alias in n.names
    }
    assert not {"fyers_relative_strength_weinstein", "ranking_snapshot"} & root_imports


def test_dmi_disabled_zones_skip_rotation_downloads():
    env = _market_fixture("ADX–DMI Scanner")
    env["st"].session_state.update(fyers_dmi_sector_filter=False,
                                   fyers_dmi_micro_filter=False)
    exec(HANDLER, env)
    env["get_main_index_history"].assert_not_called()
    env["get_history"].assert_not_called()
    env["_shared_adjusted_daily_download"].assert_not_called()
    env["_weekly_200_download"].assert_not_called()


def test_dmi_sector_only_skips_micro_download():
    env = _market_fixture("ADX–DMI Scanner")
    env["st"].session_state.update(fyers_dmi_sector_filter=True,
                                   fyers_dmi_micro_filter=False)
    exec(HANDLER, env)
    env["get_main_index_history"].assert_called_once()
    assert env["get_history"].call_count == 2
    env["_shared_adjusted_daily_download"].assert_not_called()
    env["_weekly_200_download"].assert_not_called()


def test_dmi_controls_render_before_rotation():
    control_index, = [i for i, node in enumerate(TREE.body)
                      if isinstance(node, ast.If)
                      and ast.unparse(node.test) == "active_page == 'ADX–DMI Scanner'"
                      and any(isinstance(n, ast.ImportFrom) and
                              any(a.name == "render_adx_dmi_controls" for a in n.names)
                              for n in node.body)]
    assert control_index < TREE.body.index(ROTATION)
