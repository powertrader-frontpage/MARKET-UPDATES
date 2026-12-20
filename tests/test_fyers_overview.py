"""Compact overview contracts without market-provider calls."""
import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app.py"
TREE = ast.parse(APP.read_text(encoding="utf-8"))


def test_compact_overview_default_and_headline_set():
    view, = [n for n in ast.walk(TREE) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "overview_view" for t in n.targets)]
    call = view.value.values[0]
    assert ast.literal_eval(call.args[1]) == ["Snapshot", "Global cues & sources", "Trend & levels"]
    assert ast.literal_eval(next(k.value for k in call.keywords if k.arg == "default")) == "Snapshot"
    headlines, = [n for n in ast.walk(TREE) if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "headline_names" for t in n.targets)]
    assert ast.literal_eval(headlines.value) == ["NIFTY 50", "BANK NIFTY", "India VIX", "Brent Crude", "USD/INR"]


def test_price_trend_and_indicators_are_available_without_auto_loading_chart():
    chart, = [n for n in ast.walk(TREE) if isinstance(n, ast.If)
              and ast.unparse(n.test) == "overview_view == 'Trend & levels'"]
    body = ast.unparse(chart)
    assert "get_history(trend_ticker, '5y', '1d')" in body
    assert "go.Indicator" in body
    assert "NIFTY 50 · QUICK SUPPORT / RESISTANCE" in body
    assert [ast.unparse(n).count("overview_fear_greed_gauge") for n in TREE.body
            if isinstance(n, ast.If) and "overview_fear_greed_gauge" in ast.unparse(n)] == [1]
    global_cues, = [n for n in ast.walk(TREE) if isinstance(n, ast.If)
                    and ast.unparse(n.test) == "overview_view == 'Global cues & sources' and sentiment_details"]
    assert any(isinstance(n, ast.Call) and ast.unparse(n.func) == "st.dataframe"
               for n in ast.walk(global_cues))
