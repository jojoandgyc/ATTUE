"""Actual archived RGB-D links and bounded backend publication; no devices."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from attue.live_graph import _Incremental
from attue.map_snapshot import MapSnapshot
from attue.submap_link import SubmapLink, link_submap
from experimental.slam.graph import load_map
import test_map_snapshot as snapshot_fixtures


ROOT = Path('/home/topeet/Desktop/ATTUE/runs/run_20261123_111804_11b61d84/slam/'
            'session-1795403885848353333-3978')


def archived(epoch):
    for file in ROOT.glob('*/graph.json'):
        meta=json.loads(file.read_text())
        if meta['epoch'][1]==epoch:
            frames,K,_=load_map(file.parent/'map.npz')
            # The current archive has unlinked identity corrections, but the
            # query convention is explicitly its original odometry poses.
            raw=meta['T_odom_from_camera']
            return [replace(frame,pose=np.asarray(pose)) for frame,pose in zip(frames,raw)],K
    raise unittest.SkipTest('original111804 submap archive unavailable')


class SubmapLinkTest(unittest.TestCase):
    def backend_pair(self, folder, previous=3, current=4):
        ref,K=archived(previous)
        query,Q=archived(current)
        backend=_Incremental(folder,{},120)
        backend._begin((1,previous))
        backend.frames=list(ref);backend.initial=[f.pose for f in ref]
        backend.poses=[f.pose for f in ref];backend.K=K
        old_scope=(backend.output.name,backend.folder.name,backend.frame_id,1,(1,previous))
        backend._begin((1,current))
        backend.K=Q
        return backend,query,old_scope

    def test_director_module_is_copied_without_algorithm_tuning(self):
        file=Path(__file__).parents[1]/'attue/submap_link.py'
        self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(),
            '29700c39713507612acf1a6e7867d756db9e13e1c56713aeeba96c1d1835863a')

    def test_original_three_successful_groups_and_one_explicit_failure(self):
        expected={(3,4):((146,196),(220,244)),
                  (20,21):((1090,1139,1186),(1240,1288)),
                  (24,25):((1366,1414,1461),(1503,1549))}
        for (old,new), (references,queries) in expected.items():
            with self.subTest(reference=old,query=new):
                ref,K=archived(old);query,Q=archived(new)
                np.testing.assert_allclose(K,Q)
                result=link_submap(ref,query,Q)
                self.assertEqual(result.status,'localized')
                self.assertEqual(result.reference_caps,references)
                self.assertEqual(result.query_caps,queries)
        ref,K=archived(25);query,Q=archived(26)
        result=link_submap(ref,query,Q)
        self.assertEqual(result.status,'no_independent_alignment')
        self.assertIsNone(result.map_from_new_odom)

    def test_backend_first_query_is_new_map_then_two_view_proof_shares_only_world_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            backend,query,old_scope=self.backend_pair(folder)
            backend.frames=query[:1];backend.initial=[f.pose for f in backend.frames]
            backend.poses=list(backend.initial)
            backend._try_submap_link()
            first=backend.snapshot(SimpleNamespace(stamp=100.),100.1)
            self.assertFalse(first.continuity_verified)
            self.assertNotEqual(first.world_scope,(old_scope[0],old_scope[2],old_scope[3]))
            backend.frames=query[:2];backend.initial=[f.pose for f in backend.frames]
            backend.poses=list(backend.initial)
            backend._try_submap_link()
            linked=backend.snapshot(SimpleNamespace(stamp=101.),101.1)
            self.assertTrue(linked.continuity_verified)
            self.assertEqual(linked.reference_scope,old_scope)
            self.assertEqual(linked.world_scope,(old_scope[0],old_scope[2],old_scope[3]))
            self.assertNotEqual(linked.scope,old_scope)
            self.assertEqual(linked.epoch,(1,4))
            self.assertEqual(linked.source_cap,244)
            self.assertEqual(linked.source_stamp,101.)
            self.assertEqual(linked.reference_caps,(146,196))
            self.assertEqual(linked.query_caps,(220,244))
            np.testing.assert_allclose(linked.T_map_from_odom,
                np.asarray(backend.submap_link.map_from_new_odom))
            restored=pickle.loads(pickle.dumps(linked))
            self.assertEqual(restored.reference_scope,old_scope)
            self.assertFalse(restored.static_points_map.flags.writeable)
            # A valid world bridge never changes the new local odometry values.
            for pose,frame in zip(backend.initial,query):
                np.testing.assert_array_equal(pose,frame.pose)
            backend.checkpoint()
            meta=json.loads((backend.folder/'graph.json').read_text())
            self.assertTrue(meta['continuity_verified'])
            self.assertEqual(meta['frame_id'],old_scope[2])

    def test_failed_matching_has_three_trials_and_never_claims_identity_alignment(self):
        with tempfile.TemporaryDirectory() as folder:
            backend,query,old_scope=self.backend_pair(folder)
            repeated=[replace(query[0],cap=300+i,device_us=500000+i) for i in range(8)]
            with patch('attue.submap_link.link_submap',return_value=SubmapLink('no_independent_alignment')) as verifier:
                for count in range(1,9):
                    backend.frames=repeated[:count]
                    backend._try_submap_link()
                    backend._try_submap_link()  # duplicate publication cannot retry
                self.assertEqual(verifier.call_count,3)
            self.assertIsNone(backend.submap_link)
            self.assertNotEqual(backend.frame_id,old_scope[2])
            np.testing.assert_array_equal(backend.world_alignment,np.eye(4))

    def test_new_camera_generation_or_changed_intrinsics_cannot_reuse_old_map(self):
        for changed in ('generation','intrinsics'):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as folder:
                backend,query,_=self.backend_pair(folder)
                backend.frames=query[:2]
                if changed=='generation':backend.epoch=(2,4)
                else:backend.K=backend.K.copy();backend.K[0,0]+=1.
                with patch('attue.submap_link.link_submap',side_effect=AssertionError('incompatible calibration')):
                    backend._try_submap_link()
                self.assertEqual(backend.link_status,'incompatible_camera')
                self.assertIsNone(backend.submap_link)

    def test_snapshot_cannot_claim_continuity_without_two_reference_and_query_caps(self):
        base=snapshot_fixtures.MapSnapshotTest().snapshot()
        reference=('session-1','old-submap','g1-e2-sub1',1,(1,1))
        for refs,queries in (((1,),(2,3)),((1,2),(3,)),((1,2),(8,9))):
            with self.subTest(refs=refs,queries=queries):
                with self.assertRaises(ValueError):
                    replace(base,continuity_verified=True,reference_scope=reference,
                            reference_caps=refs,query_caps=queries,link_status='localized')


if __name__=='__main__':unittest.main()
