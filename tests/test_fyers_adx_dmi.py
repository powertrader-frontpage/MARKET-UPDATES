import numpy as np
import pandas as pd
import pytest
from fyers_adx_dmi_engine import signals, aggregate_bars, indicators, wilder_rma, latest_signals, adx_colours


def fixture(adx=(19.,22.), bull=True, opposite=25.):
    n=len(adx)
    return pd.DataFrame({"ADX":list(adx),"+DI":[35. if bull else opposite]*n,
                         "-DI":[opposite if bull else 35.]*n,"Close":[100.]*n,
                         "EMA 20":[105. if bull else 95.]*n,"EMA 50":[90. if bull else 110.]*n})


@pytest.mark.parametrize("bull",[True,False])
@pytest.mark.parametrize("opposite",[15.,25.])
def test_fresh_orange_and_light_to_dark(bull,opposite):
    direction="Bullish" if bull else "Bearish"
    zones=("Leading","Improving") if bull else ("Lagging","Weakening")
    for adx in ((19.,22.),(27.,24.,26.),(25.,25.,26.)):
        f=fixture(adx,bull,opposite)
        assert signals(f,True,*zones)[direction].iloc[-1]
        assert not signals(f,True,zones[0],"Unknown")[direction].iloc[-1]
    f=fixture(bull=bull,opposite=opposite)
    f.loc[1,"Close"]=f.loc[1,"EMA 50"]
    assert signals(f,True,*zones)[direction].iloc[-1]


@pytest.mark.parametrize("bull",[True,False])
@pytest.mark.parametrize("adx,expected",[
    ((19.,20.),False),((20.,21.),True),((19.,21.),True),
    ((21.,22.),False),((22.,19.),False),((19.,19.9),False),
    ((np.nan,22.),False),((19.,np.inf),False),
    ((21.,22.,23.),False),((25.,23.,24.),True),
    ((25.,25.,26.),True),((25.,23.,23.),False),
])
def test_colour_boundary_and_no_repeated_qualification(bull,adx,expected):
    direction="Bullish" if bull else "Bearish"
    assert bool(signals(fixture(adx,bull),sector_filter=False,micro_filter=False)[direction].iloc[-1])==expected


@pytest.mark.parametrize("bull",[True,False])
def test_dominance_and_default_ema(bull):
    direction="Bullish" if bull else "Bearish"
    dominant="+DI" if bull else "-DI"
    def qualifies(f,ema=True):
        return bool(signals(f,ema,sector_filter=False,micro_filter=False)[direction].iloc[-1])
    assert qualifies(fixture(bull=bull))
    for di in (22.,25.,21.):
        f=fixture(bull=bull)
        f.loc[1,dominant]=di
        assert not qualifies(f)
    for bad in (np.nan,90. if bull else 110.,89. if bull else 111.):
        f=fixture(bull=bull)
        f.loc[1,"EMA 20"]=bad
        assert not qualifies(f)
        assert qualifies(f,False)


def test_dark_repeats_and_genuine_light_reset():
    f=fixture((19.,22.,23.,22.,24.,25.,19.,22.))
    assert signals(f,True,"Leading","Improving").Bullish.tolist()==[False,True,False,False,True,False,False,True]


def test_opposite_colour_is_not_a_qualifying_transition():
    f=fixture((28.,25.,26.),True,15.)
    f.loc[:1,["+DI","-DI"]]=[15.,35.]
    assert adx_colours(f).tolist()==["Unknown","Light red","Dark green"]
    assert not signals(f,True,"Leading","Improving").Bullish.iloc[-1]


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
    assert v["+DI"].iloc[:21].isna().all()
    assert np.isfinite(v["+DI"].iloc[21])
    assert v["ADX"].iloc[:34].isna().all()
    assert np.isfinite(v["ADX"].iloc[34])
    dx=100*(v["+DI"]-v["-DI"]).abs()/(v["+DI"]+v["-DI"]).mask((v["+DI"]+v["-DI"])==0,1.)
    assert v["ADX"].iloc[34] == pytest.approx(dx.iloc[21:35].mean())
    assert v["ADX"].iloc[35] == pytest.approx((13*v["ADX"].iloc[34]+dx.iloc[35])/14)
    pd.testing.assert_series_equal(v["EMA 20"],close.ewm(span=20,adjust=False,min_periods=20).mean(),check_names=False)



def test_wilder_seed_and_recursion_known_numbers():
    f=pd.Series([np.nan,2.,4.,8.,2.])
    actual=wilder_rma(f,2)
    np.testing.assert_allclose(actual,[np.nan,np.nan,3.,5.5,3.75],equal_nan=True)


def test_directional_movement_manual_ohlc_reference():
    f=pd.DataFrame({"High":[10.,12.,11.,13.,12.],
                    "Low":[8.,9.,7.,8.,6.],
                    "Close":[9.,11.,8.,12.,7.]})
    v=indicators(f,period=2,smoothing=2)
    assert v["+DI"].iloc[:2].isna().all()
    assert v["ADX"].iloc[:3].isna().all()
    np.testing.assert_allclose(v["+DI"].iloc[2:],[100/3.5,150/4.25,75/5.125])
    np.testing.assert_allclose(v["-DI"].iloc[2:],[100/3.5,50/4.25,125/5.125])
    np.testing.assert_allclose(v["ADX"].iloc[3:],[25.,25.])


def test_zero_directional_movement_with_positive_true_range():
    f=pd.DataFrame({"High":[101.]*6,"Low":[99.]*6,"Close":[100.]*6})
    v=indicators(f,period=2,smoothing=2)
    assert (v["+DI"].iloc[2:]==0).all()
    assert (v["-DI"].iloc[2:]==0).all()
    assert (v["ADX"].iloc[3:]==0).all()


def test_qualified_result_contains_previous_values_and_exact_candle(monkeypatch):
    idx=pd.date_range("2026-12-01",periods=50,tz="Asia/Kolkata")
    bars=pd.DataFrame({"Open":100.,"High":102.,"Low":99.,"Close":101.,
                       "Volume":1.,"End":idx+pd.Timedelta(hours=15,minutes=30)},index=idx)
    values=fixture(tuple([19.]*49+[22.]))
    values.index=idx
    monkeypatch.setattr("fyers_adx_dmi_engine.indicators",lambda b:values)
    result=latest_signals(bars,bars.End.iloc[-1],False,None,None,False,False)
    assert len(result)==1
    item=result[0]
    assert item["Previous ADX"]==19.
    assert item["Previous +DI"]==35.
    assert item["Previous -DI"]==25.
    assert item["ADX"]==22.
    assert item["Status"]=="Confirmed"
    assert item["Candle"]==idx[-1].isoformat()
    assert item["Candle end"]==bars.End.iloc[-1].isoformat()
    assert item["History bars"]==50
    assert item["Previous ADX Colour"]=="Orange"
    assert item["ADX Colour"]=="Dark green"
    assert latest_signals(bars,bars.End.iloc[-1]-pd.Timedelta(minutes=1),True,None,None,False,False)==[]
