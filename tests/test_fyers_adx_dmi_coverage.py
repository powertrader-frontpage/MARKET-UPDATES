import pandas as pd
from unittest.mock import patch
import pytest
from fyers_adx_dmi_scanner import classify_universe, history_with_retry, RateLimited


def test_coverage_counts_are_independent_of_zone_filter():
    master=pd.DataFrame([
        {"Official_Sector":"S","Microsector":"M1","Stock_Tickers":"A,B"},
        {"Official_Sector":"S","Microsector":"M2","Stock_Tickers":"C"},
        {"Official_Sector":"S","Microsector":"M3","Stock_Tickers":"D"},
    ])
    eligible,counts=classify_universe(master,{"S":"Leading"},{"M1":"Improving","M2":"Lagging"},{"A","C","D"},"F&O")
    assert [x[0] for x in eligible]==["A"]
    assert counts["Master"]==4
    assert counts["Master F&O"]==3
    assert counts["Master Non-F&O"]==1
    assert counts["Segment total"]==3
    assert counts["Zone excluded"]==1
    assert counts["Zone unavailable"]==1


def test_rate_limit_retries():
    with patch("fyers_adx_dmi_scanner.history",side_effect=[RateLimited(60), "ok"]) as fetch, patch("fyers_adx_dmi_scanner.time.sleep") as sleep:
        assert history_with_retry("x")== "ok"
        assert fetch.call_count==2
        sleep.assert_called_once_with(60)


def test_rate_limit_bounded():
    with patch("fyers_adx_dmi_scanner.history",side_effect=RateLimited(60)) as fetch, patch("fyers_adx_dmi_scanner.time.sleep") as sleep:
        with pytest.raises(RateLimited):
            history_with_retry("x")
        assert fetch.call_count==3
        assert sleep.call_count==2


@pytest.mark.parametrize("date",["2026-12-25","2026-12-26","2027-01-26"])
def test_regular_market_closed_on_holiday_or_weekend(date):
    from fyers_adx_dmi_scanner import regular_session_day, expected_intraday, market_closed
    now=pd.Timestamp(date+" 13:50",tz="Asia/Kolkata")
    assert not regular_session_day(now)
    assert market_closed(now)
    assert expected_intraday(now) is None


def test_christmas_previous_regular_session():
    from fyers_adx_dmi_scanner import previous_regular_session, regular_session_day, expected_intraday
    now=pd.Timestamp("2026-12-25 13:50",tz="Asia/Kolkata")
    assert str(previous_regular_session(now))=="2026-12-24"
    monday=pd.Timestamp("2026-12-28 13:50",tz="Asia/Kolkata")
    assert regular_session_day(monday)
    assert expected_intraday(monday)==pd.Timestamp("2026-12-28 13:45",tz="Asia/Kolkata")
