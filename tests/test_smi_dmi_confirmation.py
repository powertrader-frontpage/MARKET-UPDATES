import unittest
from smi_dmi_confirmation import Reading, fresh_alignment, TIMEFRAMES

class TestAlignment(unittest.TestCase):
    def test_buy_sell_orders_and_simultaneous(self):
        for sign, direction in [(1, 'BUY'), (-1, 'SELL')]:
            def r(s, d, a=15):
                return Reading(sign*s, 0, 20+sign*d, 20, a)
            for old_s, old_d, trigger in [(1,-1,'DMI'),(-1,1,'SMI'),(-1,-1,'Both'),(0,0,'Both')]:
                with self.subTest(direction=direction, trigger=trigger):
                    event = fresh_alignment(r(old_s,old_d),r(1,1,16),closed=True)
                    self.assertEqual((event['direction'],event['trigger'],event['adx_slope']), (direction,trigger,'Rising'))
            self.assertIsNone(fresh_alignment(r(1,1),r(1,1),closed=True))
            self.assertIsNone(fresh_alignment(r(-1,-1),r(1,0),closed=True))
            self.assertIsNone(fresh_alignment(r(-1,-1),r(1,1),closed=False))
            self.assertEqual(fresh_alignment(r(1,0),r(1,1,10),closed=True)['adx_slope'],'Falling')
    def test_missing_and_unknown_strength(self):
        old = Reading(0,1,20,21)
        now = Reading(2,1,22,21)
        self.assertEqual(fresh_alignment(old,now,closed=True)['adx_slope'],'Unknown')
        self.assertIsNone(fresh_alignment(Reading(float('nan'),1,20,21),now,closed=True))
    def test_frames(self):
        self.assertEqual(len(set(TIMEFRAMES)),9)

if __name__ == '__main__':
    unittest.main()
