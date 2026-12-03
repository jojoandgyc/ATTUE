"""Read-only field baseline for the next matched ATTUE follow run."""
from pathlib import Path
import unittest

from scripts.audit_follow_stalls import audit


RUN=Path(__file__).resolve().parents[1]/"runs/run_20261125_162703_5929662e"


@unittest.skipUnless((RUN/"events.jsonl").is_file(),"requires the original 2026-11-25 field run")
class FollowStallAuditTest(unittest.TestCase):
    def test_baseline_keeps_stop_reasons_and_two_recovery_phases_separate(self):
        result=audit(RUN)
        self.assertEqual((result["zero_requests"],result["control_ticks"]),(593,724))
        self.assertEqual((result["feedback_zero_samples"],result["feedback_samples"]),(264,384))
        self.assertEqual(result["zero_reasons"]["awaiting_route"],166)
        self.assertEqual(result["zero_reasons"]["wheel_history_gap"],153)
        self.assertAlmostEqual(result["longest_zero_request_s"],12.418,places=2)
        longest=max((v for v in result["wheel_gap_recovery"] if v["new_route_after_evidence_s"] is not None),
                    key=lambda v:v["new_route_after_evidence_s"])
        self.assertAlmostEqual(longest["evidence_recovered_s"],.464,places=2)
        self.assertAlmostEqual(longest["new_route_after_evidence_s"],6.490,places=2)
        self.assertEqual(result["terminal"]["mechanical_stillness"],"unknown")


if __name__=="__main__":
    unittest.main()