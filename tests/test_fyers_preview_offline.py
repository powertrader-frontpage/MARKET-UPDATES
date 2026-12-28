"""Smoke the real Streamlit entry point. No tokens or external providers needed."""
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_preview_snapshot_warm_redraw_trend_and_archive():
    st.cache_data.clear()
    dates = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=320, name="Date")
    close = 100 + np.arange(len(dates)) / 5
    fixture = pd.DataFrame({"Open": close - .4, "High": close + 1, "Low": close - 1,
                            "Close": close, "Volume": 10000}, index=dates)

    def offline_download(tickers, *args, **kwargs):
        if isinstance(tickers, (list, tuple)):
            return pd.concat({ticker: fixture for ticker in tickers}, axis=1) if tickers else pd.DataFrame()
        return fixture.copy()

    def offline_history(**kwargs):
        return fixture.copy()

    def no_http(*args, **kwargs):
        raise requests.ConnectionError("HTTP blocked in the offline preview test")

    def run_page(at, name):
        started = perf_counter()
        at.run()
        print(f"{name}: {perf_counter() - started:.3f}s (synthetic data, local AppTest)")
        assert not at.exception, [e.message for e in at.exception]

    with (patch.object(requests.sessions.Session, "request", side_effect=no_http),
          patch.object(yfinance, "Ticker", return_value=SimpleNamespace(history=offline_history, info={})),
          patch.object(yfinance, "download", side_effect=offline_download) as download):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
        run_page(at, "Cold snapshot")
        assert [metric.label for metric in at.metric][:5] == ["NIFTY 50", "BANK NIFTY", "India VIX", "Brent Crude", "USD/INR"]
        assert not at.get("plotly_chart")
        cold_downloads = download.call_count
        run_page(at, "Warm snapshot")
        assert download.call_count == cold_downloads
        print(f"Mock bulk-provider calls: {cold_downloads} cold, 0 additional on warm redraw")

        at.session_state["dashboard_overview_view"] = "Trend & levels"
        run_page(at, "Trend and levels")
        assert len(at.get("plotly_chart")) >= 2

        at.session_state["mit_workspace_v2"] = "Rotation"
        at.session_state["mit_workspace_module_v2_Rotation"] = "Historical Rotation"
        run_page(at, "Archive before load")
        assert any("Load the saved archive" in i.value for i in at.info)
        at.button(key="load_historical_rotation").click()
        run_page(at, "Archive loaded")
        assert any("Historical rotation heatmaps" in h.value for h in at.header)
        assert len(at.dataframe) >= 1
