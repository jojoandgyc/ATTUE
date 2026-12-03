import unittest

import numpy as np

from attue.history_stream_replay import Exposure, paced


class HistoryStreamReplayTests(unittest.TestCase):
    def test_real_history_kernel_publishes_same_cells_and_expires(self):
        a=np.zeros((13,16),np.int8)
        b=np.full_like(a,-1)
        a[6,8]=1
        b[5,9]=1
        frames=[Exposure(8,1,0,10000,4.,(0.,0.,0.),a,10000,"synthetic"),
                Exposure(11,1,0,310000,4.3,(0.,0.,0.),b,310000,"synthetic")]
        results=[paced(frames,.1,(-.8,-.6),5.,.18,mode) for mode in (False,True)]
        for result in results:
            self.assertEqual(result["actually_published"], 2)
            self.assertEqual([b["cap"] for b in result["builds"]], [8,11])
            self.assertGreater(result["expired_map_ticks"], 0)
            self.assertEqual(result["serviced_slots"]+result["missed_slots"],result["scheduled_slots"])
            for r in result["ticks"]:
                if r["used_cap"] is not None:
                    self.assertLessEqual(r["used_map_age_ms"],180.)
                    self.assertEqual(r["used_generation"],0)
        self.assertEqual([b["crc32"] for b in results[0]["builds"]],[b["crc32"] for b in results[1]["builds"]])


if __name__=="__main__":
    unittest.main()
