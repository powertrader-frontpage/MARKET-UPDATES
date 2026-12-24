import pandas as pd
import pytest

from fyers_adx_dmi_engine import signals
from fyers_adx_dmi_scanner import classify_universe


@pytest.mark.parametrize("bull", [True, False])
@pytest.mark.parametrize("sector_filter,micro_filter", [(False,False),(True,False),(False,True),(True,True)])
def test_independent_optional_rotation_filters(bull,sector_filter,micro_filter):
    n=3
    direction="Bullish" if bull else "Bearish"
    good="Leading" if bull else "Lagging"
    bad="Lagging" if bull else "Leading"
    values=pd.DataFrame({"ADX":[10.]*n+[22.],"+DI":[35. if bull else 20.]*(n+1),
                         "-DI":[20. if bull else 35.]*(n+1),"Close":[100.]*(n+1),
                         "EMA 20":[105. if bull else 95.]*(n+1),"EMA 50":[90. if bull else 110.]*(n+1)})
    for sz in (good,bad,None):
        for mz in (good,bad,None):
            expected=(not sector_filter or sz==good) and (not micro_filter or mz==good)
            result=signals(values,n,True,sz,mz,sector_filter,micro_filter)
            assert bool(result[direction].iloc[-1])==expected
    values.loc[0,"ADX"]=20.
    assert not signals(values,n,False,good,good,sector_filter,micro_filter)[direction].iloc[-1]


@pytest.mark.parametrize("sf,mf,expected",[
    (False,False,["A","B","C","D"]),
    (True,False,["A","B","C"]),
    (False,True,["A","B","D"]),
    (True,True,["A"]),
])
def test_optional_filters_universe(sf,mf,expected):
    master=pd.DataFrame([
        {"Official_Sector":"S1","Microsector":"M1","Stock_Tickers":"A"},
        {"Official_Sector":"S1","Microsector":"M2","Stock_Tickers":"B"},
        {"Official_Sector":"S1","Microsector":"M3","Stock_Tickers":"C"},
        {"Official_Sector":"S2","Microsector":"M2","Stock_Tickers":"D"},
    ])
    eligible,counts=classify_universe(master,{"S1":"Leading"},{"M1":"Improving","M2":"Lagging"},
                                     {"A","B","C","D"},"F&O",sf,mf)
    assert [x[0] for x in eligible]==expected
    assert counts["Segment total"]==4
    assert counts["Zone excluded"]+counts["Zone unavailable"]+len(eligible)==4
