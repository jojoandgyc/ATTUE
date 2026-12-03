"""Per-source visual loss/latency diagnostics without hardware or wall-clock races."""
from dataclasses import replace
import threading
from types import SimpleNamespace
import unittest

from attue.live_frontend import LiveFrontend
from attue.live_mapping import MappingWorker
from attue.live_sensor import LiveSensorHub
from test_live_mapping import MOUNT
from test_raw_visual_fanout import RawHub, wait_until
from test_follow_shadow import grid


class TraceHub(RawHub):
    def __init__(self):
        super().__init__()
        self.mask=None

    def visual_for(self, packet):
        return None if self.mask is None else replace(packet,person_boxes=(),visual_mask_received_s=self.mask)


class VisualTraceTest(unittest.TestCase):
    def test_hub_marks_registered_ticket_and_join_slot_overwrites(self):
        records=[]
        hub=LiveSensorHub(MOUNT,clock=lambda:11.,visual_trace=lambda _,**v:records.append(v))
        hub.generation=1
        hub.set_registered_reader(lambda *_:None)
        hub.registered(1,10.)
        hub.registered(1,10.03)
        for cap,stamp in ((1,10.),(2,10.03)):
            hub.depths[1,stamp]=(None,{})
            hub.image(cap,stamp,1,None)
        self.assertEqual([(r["phase"],r["capture_source"]) for r in records],
            [("registered_ticket_overwritten",10.),("joined_source_overwritten",10.)])
        self.assertEqual(records[1]["replacing_cap"],2)

    def test_per_cap_mask_late_expired_and_frontend_replaced(self):
        rows=[]
        hub=TraceHub()
        log=SimpleNamespace(emit=lambda k,**v:rows.append((k,v)))
        now=[10.04]
        front=LiveFrontend(hub,MOUNT,log,clock=lambda:now[0],raw_fanout=True,
                           on_visual=lambda _:True,visual_trace=True)
        self.addCleanup(front.close)

        def offer(cap,boxes):
            hub.offer(replace(grid().packet,cap=cap,hub_ready_s=10.02,person_boxes=boxes))
            front._ingest()

        offer(1,None)
        self.assertEqual([r[1]["phase"] for r in rows],["no_mask_at_ingest","waiting_for_mask"])
        now[0]=hub.mask=10.07
        front._retry_visual()
        arrival=next(v for _,v in rows if v["phase"]=="mask_arrived_while_waiting")
        self.assertEqual((arrival["cap"],arrival["mask_received"],arrival["mask_deadline"]),(1,10.07,10.12))
        hub.mask=None
        offer(2,None)
        now[0]=10.14
        front._retry_visual()
        self.assertIn((2,"mask_wait_expired"),[(v["cap"],v["phase"]) for _,v in rows])
        offer(3,())
        offer(4,())
        dropped=next(v for _,v in rows if v["phase"]=="frontend_overwritten")
        self.assertEqual((dropped["cap"],dropped["replacing_cap"]),(3,4))

    def test_mapper_distinguishes_overwritten_source_and_exception(self):
        records=[]
        worker=MappingWorker(MOUNT,trace=lambda k,**v:records.append(v),visual_only=True)
        entered,release=threading.Event(),threading.Event()

        def failing(packet):
            if packet.cap==1:
                entered.set()
                if not release.wait(2.):
                    raise RuntimeError("fixture timeout")
            raise ValueError("synthetic estimator failure")

        worker.mapper.process=failing
        worker.start()
        try:
            for cap in (1,2,3):
                self.assertTrue(worker.submit(replace(grid().packet,cap=cap)))
                if cap==1:
                    self.assertTrue(entered.wait(2.))
            dropped=next(v for v in records if v["phase"]=="mailbox_overwritten")
            self.assertEqual((dropped["cap"],dropped["replacing_cap"]),(2,3))
            self.assertLessEqual(dropped["queued_at"],dropped["at"])
            release.set()
            wait_until(lambda:any(v["phase"]=="processed" and v["cap"]==3 for v in records))
        finally:
            release.set()
            worker.close()
        failures=[v for v in records if v["phase"]=="processed"]
        self.assertEqual([v["cap"] for v in failures],[1,3])
        for v in failures:
            self.assertEqual(v["error"],"ValueError: synthetic estimator failure")
            self.assertLessEqual(v["queued_at"],v["started_at"])
            self.assertLessEqual(v["started_at"],v["completed_at"])