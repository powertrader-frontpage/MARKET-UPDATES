import unittest
import numpy as np
import pandas as pd
from smi_dmi_indicators import indicators, latest_event

class TestIndicators(unittest.TestCase):
    def setUp(self):
        self.c = pd.Series(np.arange(100., 200.))
        self.f = pd.DataFrame({'High':self.c+1,'Low':self.c-1,'Close':self.c})
    def test_trends(self):
        v=indicators(self.f).iloc[-1]
        self.assertGreater(v.plus_di,v.minus_di)
        self.assertAlmostEqual(v.adx,100)
        f=self.f.iloc[::-1].reset_index(drop=True)
        v=indicators(f).iloc[-1]
        self.assertGreater(v.minus_di,v.plus_di)
        self.assertAlmostEqual(v.adx,100)
    def test_flat(self):
        f=pd.DataFrame({'High':[100.]*100,'Low':[100.]*100,'Close':[100.]*100})
        self.assertIsNone(latest_event(f,closed=True,history_verified=True))
    def test_reject_bad_data(self):
        f=self.f.copy(); f.loc[98,'High']=np.nan
        with self.assertRaises(ValueError): indicators(f)
        with self.assertRaises(ValueError): indicators(self.f.iloc[::-1])
        self.assertIsNone(latest_event(f,closed=False,history_verified=True))
        self.assertIsNone(latest_event(f,closed=True,history_verified=False))
    def test_prefix_invariance(self):
        pd.testing.assert_frame_equal(indicators(self.f.iloc[:80]),indicators(self.f).iloc[:80])

if __name__=='__main__': unittest.main()
