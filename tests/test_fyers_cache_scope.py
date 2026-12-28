"""Exercise the quote and refresh blocks from app.py with no network or secrets."""
import ast
from contextlib import nullcontext
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from zoneinfo import ZoneInfo

APP = Path(__file__).resolve().parents[1] / "app.py"
TREE = ast.parse(APP.read_text(encoding="utf-8"))


def run(nodes, env):
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(APP), "exec"), env)


class Clock:
    seconds = 0

    def now(self, tz):
        return datetime(2026, 12, 18, 15, tzinfo=tz) + timedelta(seconds=self.seconds)

    def cache_data(self, ttl, show_spinner):
        assert ttl == 10 and not show_spinner

        def wrap(fn):
            cache = {}

            @wraps(fn)
            def invoke(*args):
                if args not in cache or self.seconds - cache[args][0] >= ttl:
                    cache[args] = (self.seconds, fn(*args))
                return cache[args][1]
            return invoke
        return wrap


class Quotes(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.state = {"fyers_access_token": "test-token"}
        self.st = SimpleNamespace(
            cache_data=self.clock.cache_data, session_state=self.state,
            expander=Mock(return_value=nullcontext()), button=Mock(return_value=False),
            info=Mock(), warning=Mock(), dataframe=Mock(), caption=Mock(),
        )
        self.api = Mock(return_value=([{"n": "NSE:NIFTY50-INDEX", "v": {"lp": 25900, "ch": 10, "chp": 0.04}}], None))
        self.env = dict(st=self.st, datetime=self.clock, ZoneInfo=ZoneInfo,
                        fyers_live_quotes=self.api,
                        fyers_credentials=Mock(return_value=("test-app",)),
                        pd=SimpleNamespace(DataFrame=list))
        start = next(i for i, n in enumerate(TREE.body) if isinstance(n, ast.Assign)
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "FYERS_BENCHMARK_SYMBOLS")
        end = next(i for i, n in enumerate(TREE.body[start:], start) if isinstance(n, ast.With)
                   and "FYERS live market snapshot" in ast.unparse(n.items[0].context_expr))
        self.setup, self.rerun = TREE.body[start:start+4], TREE.body[start+4:end+1]
        run(self.setup, self.env)

    def visit(self, page="Main Dashboard", clicked=False):
        self.env["active_page"] = page
        self.st.button.return_value = clicked
        run(self.rerun, self.env)

    def test_overview_cold_warm_and_expired(self):
        self.visit()
        self.assertEqual(25900, self.state["fyers_quote_snapshot"]["NSE:NIFTY50-INDEX"]["Last price"])
        first_time = self.state["fyers_quote_snapshot_at"]
        self.clock.seconds = 7
        self.visit()
        self.api.assert_called_once()
        self.assertEqual(first_time, self.state["fyers_quote_snapshot_at"])
        self.clock.seconds = 11
        self.visit()
        self.assertEqual(2, self.api.call_count)
        self.assertNotEqual(first_time, self.state["fyers_quote_snapshot_at"])

    def test_other_module_no_auto_call_even_after_expiry(self):
        self.visit()
        self.clock.seconds = 15
        self.visit("RSI + ADX Scanner")
        self.visit("Sector Rotation")
        self.api.assert_called_once()

    def test_other_module_manual_fetch_only(self):
        self.visit("News Intelligence")
        self.api.assert_not_called()
        self.visit("News Intelligence", clicked=True)
        self.api.assert_called_once_with("test-app", "test-token", self.env["FYERS_QUOTE_SYMBOLS"])
        self.assertIn("fyers_quote_snapshot_rows", self.state)

    def test_cache_isolates_app_and_access_token(self):
        self.visit()
        self.state["fyers_access_token"] = "other-token"
        self.visit()
        self.env["fyers_credentials"].return_value = ("other-app",)
        self.visit()
        self.assertEqual([("test-app", "test-token"), ("test-app", "other-token"),
                          ("other-app", "other-token")],
                         [call.args[:2] for call in self.api.call_args_list])

    def test_disconnect_and_quote_failure(self):
        self.state.pop("fyers_access_token")
        self.visit(clicked=True)
        self.api.assert_not_called()
        self.st.info.assert_called_once()
        self.state["fyers_access_token"] = "test-token"
        self.visit()
        self.clock.seconds = 12
        self.api.return_value = ([], "FYERS unavailable")
        self.visit()
        self.assertEqual("FYERS unavailable", self.state["fyers_quote_error"])
        self.assertNotIn("fyers_quote_snapshot", self.state)

    def test_manual_failure_clears_previous_snapshot(self):
        self.visit()
        self.clock.seconds = 12
        self.api.return_value = ([], "FYERS unavailable")
        self.visit("Sector Rotation", clicked=True)
        self.assertNotIn("fyers_quote_snapshot", self.state)
        self.st.warning.assert_called_once()


class CacheScope(unittest.TestCase):
    def test_sector_refresh_clears_only_selected_symbols_and_benchmark(self):
        node, = [n for n in ast.walk(TREE) if isinstance(n, ast.With)
                 and "Sector constituent stocks" in ast.unparse(n.items[0].context_expr)]
        cache = Mock()
        st = SimpleNamespace(selectbox=Mock(return_value="IT"), button=Mock(return_value=True),
                             spinner=Mock(return_value=nullcontext()))
        run(node.body[:6], {"st": st, "SECTOR_STOCKS": {"IT": ["Z", "Y"]},
                            "_shared_adjusted_daily_download": cache})
        cache.clear.assert_called_once_with(("Y", "Z", "^CRSLDX"))
        cache.assert_called_once_with(("Y", "Z", "^CRSLDX"))

    def test_stock_selection_refresh_matches_only_its_cache_keys(self):
        page, = [n for n in TREE.body if isinstance(n, ast.If)
                 and ast.unparse(n.test) == "active_page == 'Stock Selection Engine'"]
        refresh, = [n for n in page.body if isinstance(n, ast.If)
                    and "refresh_stock_selection_engine" in ast.unparse(n.test)]
        symbols, = [n for n in page.body if isinstance(n, ast.Assign)
                    and ast.unparse(n.targets[0]) == "_selection_symbols"]
        bulk, history = Mock(), Mock()
        st = SimpleNamespace(button=Mock(return_value=True), rerun=Mock())
        run([symbols, refresh], dict(st=st, _selection_bulk_daily_download=bulk,
            get_history=history, INDEXES={"NIFTY 50": "^NSEI"},
            SECTOR_TICKERS={"IT": "IT", "IT duplicate": "IT", "Bank": "BANK"},
            MICRO_SECTORS={"Group 1": ("IT", ["Z", "A"]), "Group 2": ("Bank", ["A"])}))
        bulk.clear.assert_called_once_with(("A", "Z", "^CRSLDX"))
        self.assertCountEqual([("^NSEI", "1y", "1d"), ("IT", "1y", "1d"), ("BANK", "1y", "1d")],
                              [c.args for c in history.clear.call_args_list])
        st.rerun.assert_called_once()


if __name__ == "__main__":
    unittest.main()
