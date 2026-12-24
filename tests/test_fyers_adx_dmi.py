import numpy as np
import pandas as pd
import pytest
from fyers_adx_dmi_engine import signals, aggregate_bars, indicators


def fixture(adx=(19.,22.), bull=True, opposite=25.):
    n=len(adx)
    return pd.DataFrame({"ADX":list(adx),"+DI":[35. if bull else opposite]*n,
                         "-DI":[opposite if bull else 35.]*n,"Close":[100.]*n,
                         "EMA 20":[105. if bull else 95.]*n,"EMA 50":[90. if bull else 110.]*n})


@pytest.mark.parametrize("bull",[True,False])
@pytest.mark.parametrize("opposite",[15.,25.])
def test_fresh_level_cross_without_di_cross_or_streak(bull,opposite):
    f=fixture(bull=bull,opposite=opposite)
    direction="Bullish" if bull else "Bearish"
    zones=("Leading","Improving") if bull else ("Lagging","Weakening")
    assert signals(f,True,*zones)[direction].iloc[-1]
    assert not signals(f.iloc[1:],False,*zones)[direction].iloc[-1]
    assert not signals(f,False,zones[0],"Unknown")[direction].iloc[-1]
    f.loc[1,"EMA 50"]=100
    assert not signals(f,True,*zones)[direction].iloc[-1]
    assert signals(f,False,*zones)[direction].iloc[-1]


@pytest.mark.parametrize("bull",[True,False])
@pytest.mark.parametrize("adx,expected",[
    ((19.,20.),False),((20.,21.),True),((19.,21.),True),
    ((21.,22.),False),((22.,19.),False),((19.,19.9),False),
    ((np.nan,22.),False),((19.,np.inf),False),
])
def test_level_boundary_and_no_repeated_qualification(bull,adx,expected):
    direction="Bullish" if bull else "Bearish"
    assert bool(signals(fixture(adx,bull),sector_filter=False,micro_filter=False)[direction].iloc[-1])==expected


@pytest.mark.parametrize("bull",[True,False])
def test_dominance_and_ema_still_mandatory(bull):
    direction="Bullish" if bull else "Bearish"
    dominant="+DI" if bull else "-DI"
    def qualifies(f):
        return bool(signals(f,sector_filter=False,micro_filter=False)[direction].iloc[-1])
    assert qualifies(fixture(bull=bull))
    for di in (22.,25.,21.):
        f=fixture(bull=bull)
        f.loc[1,dominant]=di
        assert not qualifies(f)
    for bad in (np.nan,90. if bull else 110.,89. if bull else 111.):
        f=fixture(bull=bull)
        f.loc[1,"EMA 20"]=bad
        assert not qualifies(f)


def test_recross_needs_only_previous_adx_at_or_below_20():
    f=fixture((19.,22.,23.,19.,22.))
    assert signals(f,False,"Leading","Improving").Bullish.tolist()==[False,True,False,False,True]


def test_session_aligned_two_hour_bars():
    idx=pd.date_range("2026-12-21 09:15",periods=13,freq="30min",tz="Asia/Kolkata")
    f=pd.DataFrame({"Open":100,"High":102,"Low":99,"Close":101,"Volume":1},index=idx)
    now=pd.Timestamp("2026-12-21 15:31",tz="Asia/Kolkata")
    bars=aggregate_bars(f,"2 hours",now)
    assert list(bars.index.strftime("%H:%M"))==["09:15","11:15","13:15","15:15"]
    assert list(bars.Volume)==[4,4,4,1]
    assert bars.End.iloc[-1].strftime("%H:%M")=="15:30"
    assert (bars.End<=now).all()


def test_indicator_index_and_ema():
    idx=pd.date_range("2026-01-01",periods=100)
    f=pd.DataFrame({"High":np.arange(100)+102,"Low":np.arange(100)+99,"Close":np.arange(100)+101},index=idx)
    v=indicators(f)
    assert v.index.equals(idx)
    assert v["EMA 50"].iloc[:49].isna().all()
    assert v["+DI"].iloc[-1]>v["-DI"].iloc[-1]


def test_independent_di_and_adx_lengths():
    idx=pd.date_range("2026-01-01",periods=100)
    close=pd.Series(100+np.arange(100)*.1+np.sin(np.arange(100)/2),index=idx)
    f=pd.DataFrame({"High":close+1,"Low":close-1,"Close":close})
    v=indicators(f)
    assert v["+DI"].iloc[:20].isna().all()
    assert v["ADX"].iloc[:33].isna().all()
    dx=100*(v["+DI"]-v["-DI"]).abs()/(v["+DI"]+v["-DI"]).replace(0,np.nan)
    pd.testing.assert_series_equal(v["ADX"],dx.ewm(alpha=1/14,adjust=False,min_periods=14).mean(),check_names=False)
    pd.testing.assert_series_equal(v["EMA 20"],close.ewm(span=20,adjust=False,min_periods=20).mean(),check_names=False)
