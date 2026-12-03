import unittest
from iota_rl.state_act.schedule import training_conditions
class ScheduleTests(unittest.TestCase):
    def test_stage_transition_and_boundaries(self):
        for seed,base in [(11,1000000),(23,1200000),(37,1400000)]:
            self.assertEqual(training_conditions(seed,200)[0],base)
            self.assertEqual(training_conditions(seed,1999)[-1],base+115199)
            self.assertLess(training_conditions(seed,199)[-1],500000)
    def test_streams_and_heldout_are_disjoint(self):
        streams=[{x for i in range(2000)for x in training_conditions(s,i)}for s in (11,23,37)]
        for a,b in [(0,1),(0,2),(1,2)]: self.assertFalse(streams[a]&streams[b])
        for values in streams:
            for start,count in [(500000,100),(700000,200),(800000,100)]:
                self.assertFalse(values&set(range(start,start+count)))
    def test_invalid_formal_continuation_rejected(self):
        for args in [(11,2000,64),(11,200,4),(7,0,64)]:
            with self.assertRaises(ValueError):training_conditions(*args)
