import numpy as np
import pandas as pd
import pytest
from fyers_adx_dmi_engine import signals, aggregate_bars, indicators


def fixture(n,bull=True):
    a=[10.] * n+[22.]
    p=[35.]*(n+1) if bull else [20.]*(n+1)
    m=[20.]*(n+1) if bull else [35.]*(n+1)
    return pd.DataFrame({"ADX":a,"+DI":p,"-DI":m,"Close":[100.]*(n+1),"EMA 50":[90. if bull else 110.]*(n+1)})


@pytest.mark.parametrize("n",[3,4,5])
@pytest.mark.parametrize("bull",[True,False])
def test_fresh_cross_and_filters(n,bull):
    f=fixture(n,bull)
    zones=("Leading","Improving") if bull else ("Lagging","Weakening")
    direction="Bullish" if bull else "Bearish"
    assert signals(f,n,True,*zones)[direction].iloc[-1]
    assert not signals(f.iloc[1:],n,False,*zones)[direction].iloc[-1]
    assert not signals(f,n,False,zones[0],"Unknown")[direction].iloc[-1]
    f.loc[n,"EMA 50"]=100
    assert not signals(f,n,True,*zones)[direction].iloc[-1]
    assert signals(f,n,False,*zones)[direction].iloc[-1]
    f.loc[0,"ADX"]=20 # touch resets lookback
    assert not signals(f,n,False,*zones)[direction].iloc[-1]


def test_cross_requires_rising_adx_and_strict_dominance():
    f=fixture(5)
    f.loc[4,"ADX"]=23
    f.loc[4,"-DI"]=24
    assert not signals(f,5,False,"Leading","Improving").Bullish.iloc[-1]
    f=fixture(5)
    f.loc[5,"+DI"]=22
    assert not signals(f,5,False,"Leading","Improving").Bullish.iloc[-1]
    f=fixture(5)
    f.loc[2,"ADX"]=np.nan
    assert not signals(f,5,False,"Leading","Improving").Bullish.iloc[-1]


def test_new_crossover_needs_new_streak():
    f=fixture(5)
    f=pd.concat([f,pd.DataFrame({"ADX":[10.,22.],"+DI":[35.,35.],"-DI":[20.,20.],"Close":[100.,100.],"EMA 50":[90.,90.]})],ignore_index=True)
    assert signals(f,5,False,"Leading","Improving").Bullish.sum()==1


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
