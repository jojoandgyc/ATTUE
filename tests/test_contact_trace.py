"""Offline source pixels, retained sweep witnesses, and later exact coverage."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from attue.contact_trace import ContactTrace, decode_codes, describe_frame
from attue.evidence_retention import ContactRetention
from attue.latest_raw import PreparedGrid, _sweep
from attue.live_mapping import MappingInput, prepare_current
from attue.perception import GRID_SHAPE
from scripts.audit_contact_trace import audit
from test_live_mapping import BINDING, H, MOUNT, W


class Model:
    def motion(self,left,right):
        return 0.,0.


def packet(cap,stamp,depth):
    return MappingInput(cap,1,round(stamp*1e6),round(stamp*1e6),stamp,stamp,
                        np.zeros(depth.shape,np.uint8),depth,BINDING,())


def layers(grid):
    return grid,grid.copy(),np.zeros(grid.shape,bool),np.empty((0,3))


class ContactTraceTest(unittest.TestCase):
    def test_exact_projection_and_raw_patch_are_logged_for_a_real_depth_return(self):
        depth=np.zeros((H,W),np.uint16)
        depth[H//2,W//2]=500
        pkt=packet(10,1.,depth)
        pkt=replace(pkt,prepared_layers=prepare_current(pkt,MOUNT))
        result=describe_frame(pkt,MOUNT,dict(axle_pose=(0.,0.,0.),reference_at=1.))
        self.assertEqual(result['near_hit_cells'],1)
        self.assertEqual(result['hit_cells'][0]['supporting_samples'],1)
        hit=result['hit_cells'][0]['samples'][0]
        self.assertEqual(hit['registered_uv'],[W//2,H//2])
        self.assertEqual(hit['depth_mm'],500)
        self.assertAlmostEqual(hit['axle_xyz_m'][0],MOUNT['camera_x_m']+.5)
        self.assertEqual(hit['depth_patch_mm'][2][2],500)
        self.assertEqual(hit['rule'],'body_height')
        np.testing.assert_array_equal(decode_codes(result['evidence_zlib_b64'],result['shape']),pkt.prepared_layers[0])
        json.dumps(result,allow_nan=False)

    def test_retained_veto_matches_first_pixel_hit_refresh_and_clear(self):
        depth=np.zeros((H,W),np.uint16)
        depth[H//2,W//2]=500
        first=packet(10,1.,depth)
        first=replace(first,prepared_layers=prepare_current(first,MOUNT))
        raw=first.prepared_layers[0]
        row,col=np.argwhere(raw==1)[0]
        empty=np.zeros_like(depth)
        holes=np.full(GRID_SHAPE,-1,np.int8)
        clear=holes.copy()
        clear[row,col]=0
        packets=[first, replace(first,cap=11,depth_exposure_s=1.1,color_exposure_s=1.1,
                            depth_device_us=1100000,color_device_us=1100000),
                 replace(packet(12,1.2,empty),prepared_layers=layers(holes)),
                 replace(packet(13,1.3,empty),prepared_layers=layers(clear))]
        memory=ContactRetention()
        records=[dict(event='attue_start',emitted_at=1.)]
        wheels=[]
        for pkt in packets:
            wheels.append((pkt.depth_exposure_s,0.,0.,True))
            occupied,unresolved=memory.update(pkt,wheels,Model())
            self.assertFalse(unresolved)
            snap=memory.trace_pose(pkt.depth_exposure_s)
            records.append(dict(event='attue_contact_trace_frame',**describe_frame(pkt,MOUNT,snap)))
            if pkt.cap==12:
                source=memory.provenance(pkt,occupied,trace=True)
                self.assertEqual(source.at(row,col),(10,1.))
                plain=memory.provenance(pkt,occupied)
                self.assertEqual(plain.rows,source.rows)
                self.assertIsNone(plain.world_at(row,col))
                ready=PreparedGrid(pkt,occupied=occupied,retained_sources=source,retention_reference_at=1.)
                veto=_sweep(ready,(0.,0.,0.),0.,0.,.1)
                self.assertEqual(str(veto),'measured_contact')
                self.assertEqual(veto.witness['source_cap'],10)
                self.assertIn('retained_world_patch',veto.witness)
                records.append(dict(event='attue_sweep_veto',stage='control_tick',t=1.25,
                                    emitted_at=1.25,witness=veto.witness))
        self.assertFalse(occupied[row,col])
        with tempfile.TemporaryDirectory() as folder:
            run=Path(folder)
            (run/'events.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            source=audit(run,10,timeline=True)['retained_sources'][0]
        self.assertTrue(source['source_trace_available'])
        patch=source['patches'][0]
        self.assertEqual(patch['coverage_after_source'],{'observed_hit':1,'unknown':1,'observed_clear':1})
        self.assertEqual(patch['coverage_after_last_block'],{'observed_clear':1})
        self.assertEqual(patch['last_hit']['cap'],11)
        self.assertEqual(patch['first_clear']['cap'],13)
        self.assertEqual(patch['unknown_low_witness_fov'],{'some_outside_image':1})
        self.assertEqual(patch['source_overlapping_hit_cells'][0]['samples'][0]['depth_mm'],500)

    def test_queue_is_bounded_and_exposes_dropped_frames(self):
        log=Mock()
        tracer=ContactTrace(log,MOUNT,capacity=1)
        pkt=packet(1,1.,np.zeros((H,W),np.uint16))
        pkt=replace(pkt,prepared_layers=layers(np.full(GRID_SHAPE,-1,np.int8)))
        tracer.submit(pkt,{})
        tracer.submit(pkt,{})
        tracer.start()
        tracer.close()
        self.assertEqual(log.emit.call_args.args,('attue_contact_trace_summary',))
        self.assertEqual(log.emit.call_args.kwargs,dict(submitted=1,dropped=1,written=1,errors=0,unfinished=False))

    def test_old_log_reports_counts_but_does_not_invent_a_depth_witness(self):
        records=[dict(event='attue_start',emitted_at=1.),
                 dict(event='near_field',near_field=dict(sampled_at=2.,close_pixels=472)),
                 dict(event='attue_sweep_veto',emitted_at=2.3,stage='control_tick',witness=dict(layer='retained',
                     source_cap=519,source_exposure=2.,camera_generation=1,view_cap=523,cell=[79,34])),
                 dict(event='attue_plan',emitted_at=4.,cap=584,blocker=['occupied',73,33],
                      blocker_source=dict(layer='retained',source_cap=519,source_exposure=2.))]
        with tempfile.TemporaryDirectory() as folder:
            run=Path(folder)
            (run/'events.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            result=audit(run,519,1)['retained_sources'][0]
        self.assertFalse(result['source_trace_available'])
        self.assertEqual(result['stages'],{'control_tick':1,'planner':1})
        self.assertEqual(result['nearby_full_image_counts'][0]['close_pixels'],472)
        self.assertEqual(result['patches'],[])