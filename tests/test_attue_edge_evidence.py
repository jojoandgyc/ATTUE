"""Exact registered edge geometry and stationary-only bearing authority."""

from dataclasses import replace
import csv
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from attue.action_execution import fresh_candidate, source_not_older
from attue.live_planner import LivePlanner
from attue.live_sensor import LiveSensorHub
from attue.perception import camera_geometry, target_observation
from test_perception import H, MOUNT, W, binding, target


EDGE = (.70, .10, 1., .90)
OWNER = (1, 3, 5)


def edge_target(cap, stamp, owner=OWNER):
    event = target(cap, stamp)
    event['target']['bbox'] = event['candidates'][0]['bbox'] = EDGE
    event['target'].update(zip(('session_id', 'binding', 'track_id'), owner))
    event['candidates'][0]['track_id'] = owner[2]
    return event


def range_at(cap, stamp, **changes):
    return dict(dict(capture_id=cap, roi_timestamp=stamp, sampled_at=stamp,
                     session_id=OWNER[0], binding=OWNER[1], source_bbox=EDGE,
                     distance_m=1.38, longitudinal_qualified=True,
                     longitudinal_reason='selected_edge_layer'), **changes)


class EdgeAuthorityTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.02
        self.binding = binding()
        distortion = self.binding['distortion']
        for key in ('k1', 'k2', 'k3', 'k4', 'k5', 'k6', 'p1', 'p2'):
            distortion[key] = 0.
        self.hub = LiveSensorHub(MOUNT, lambda: self.now)
        self.hub.calibration(self.binding)
        self.hub.operator(None)
        self.image = np.zeros((H, W), np.uint8)
        self.depth = np.full((H, W), 2300, np.uint16)
        self.depth[25:99, 145:] = 1360
        self.hub.image(1, 10., 1, self.image)
        self.publish(target(1, 10.))
        self.hub.take_people()

    def publish(self, event):
        self.hub.infrared(None, self.now)
        self.hub.target(event['target'], event['candidates'], event.get('correction'), event.get('reacquire'))

    def edge(self, cap, stamp, *, depth=None, image=True, generation=1, owner=OWNER, **changes):
        self.now = stamp+.02
        if image:
            self.hub.image(cap, stamp, generation, self.image)
        if depth is not None:
            us = round(stamp*1e6)
            self.hub.depth(stamp, generation, depth,
                dict(source_monotonic=stamp, capture_generation=generation, timestamp_source='color:global,depth:global',
                     color_device_us=us, depth_device_us=us-200,
                     color_capture_monotonic=stamp, depth_capture_monotonic=stamp-.0002))
        event = edge_target(cap, stamp, owner)
        event.update(changes)
        self.publish(event)
        return self.hub.take_people()

    def test_stationary_turn_until_exact_foreground_metric(self):
        before, = self.edge(2, 10.12, depth=self.depth)
        self.assertEqual((before.status, before.xy, self.hub.authority()), ('edge_bearing_only', None, (1, None)))
        self.assertIsNone(self.hub.exploration_support(self.now))
        loss = self.hub.loss_search(self.now)
        self.assertEqual((loss.anchor, loss.loss_cap, loss.direction), ((1, 10.), 2, -1))
        cells = np.zeros((160, 150), np.int8)
        plan = LivePlanner().plan(cells, cells.astype(bool), origin=(-.5, -4.), resolution=.05,
            pose_odom=(0., 0., 0.), cap=2, epoch=(1, 1), map_stamp=10.13, target_odom=None,
            target_id=OWNER, target_stamp=loss.anchor_s, now=self.now, current_grid=cells,
            search=loss, turn_remaining=math.radians(20.))
        self.assertEqual((plan.action, plan.distance_m, plan.authority_stamp), ('search_right', 0., 10.12))
        self.assertTrue(fresh_candidate(SimpleNamespace(plan=plan), self.now, not_before=10.12))
        self.assertIsNone(self.hub.route_interlock(self.now, 1, plan))
        self.assertEqual(self.hub.execution_interlock(self.now, 1, replace(plan, distance_m=.2)), 'loss_search_ended')
        old = replace(plan, search_anchor=None, target_stamp=10.)
        self.assertEqual(self.hub.execution_interlock(self.now, 1, old), 'edge_metric_unavailable')

        self.hub.range(range_at(2, 10.12, sampled_at=10.13))
        self.assertFalse(self.hub.take_people())
        self.hub.range(range_at(2, 10.12, longitudinal_reason='qualified_edge_reference'))
        self.assertIsNone(self.hub.take_people()[0].xy)
        self.hub.range(range_at(2, 10.12))
        measured, = self.hub.take_people()
        self.assertEqual((measured.status, measured.identity), ('valid', OWNER))
        self.assertAlmostEqual(measured.exposure_s, 10.1198)
        self.assertIsNotNone(measured.xy)
        self.assertEqual(self.hub.authority(), (1, OWNER))
        self.assertIsNone(self.hub.loss_search(self.now))
        self.assertEqual(self.hub.route_interlock(self.now, 1, plan), 'loss_search_ended')
        self.assertEqual(self.hub.execution_interlock(self.now, 1, old), 'edge_metric_unavailable')
        authorized = replace(old, target_stamp=measured.exposure_s)
        self.assertIsNone(self.hub.route_interlock(self.now, 1, authorized))
        self.assertEqual(measured.authority_s, 10.12)
        self.assertTrue(source_not_older(SimpleNamespace(plan=replace(authorized, authority_stamp=measured.authority_s),
                                                       observation=SimpleNamespace(camera_generation=1)),
                                         SimpleNamespace(plan=plan, observation=SimpleNamespace(camera_generation=1))))
        self.hub.range(range_at(2, 10.12, longitudinal_qualified=False, longitudinal_reason='source_withdrawn'))
        self.assertEqual(self.hub.execution_interlock(self.now, 1, authorized), 'edge_metric_unavailable')
        self.assertIsNone(self.hub.take_people()[0].xy)

    def test_competing_person_and_missing_rgb_never_become_bearings(self):
        self.hub.image(2, 10.10, 1, None)
        missing, = self.edge(2, 10.10, image=False, depth=self.depth)
        self.assertIsNone(missing.xy)
        self.assertIsNone(self.hub.loss_search(self.now))
        self.hub.range(range_at(2, 10.10))
        self.assertIsNone(self.hub.take_people()[0].xy)
        event = edge_target(3, 10.20)
        people = [*event['candidates'], dict(track_id=6, bbox=(.82, .1, .98, .9), ambiguous=False)]
        after, = self.edge(3, 10.20, depth=self.depth, candidates=people)
        self.assertEqual((after.status, after.xy), ('overlapping_person_on_torso', None))
        self.assertIsNone(self.hub.loss_search(self.now))
        self.hub.range(range_at(3, 10.20))
        self.assertIsNone(self.hub.take_people()[0].xy)
        self.assertIsNone(self.hub.exploration_support(self.now))

    def test_left_edge_projects_the_measured_foreground_to_the_left(self):
        bbox = (0., .1, .3, .9)
        event = edge_target(2, 10.14)
        event['target']['bbox'] = event['candidates'][0]['bbox'] = bbox
        geometry = camera_geometry(self.binding, self.depth.shape)
        point = target_observation(self.depth[:, ::-1].copy(), geometry, MOUNT,
                                   event, range_at(2, 10.14, source_bbox=bbox), edge_continuity=True)
        self.assertEqual((point['target_status'], point['target_edge_direction']), ('valid', 1))
        self.assertGreater(point['target_xy'][1], 0.)

    def test_first_bearing_after_400ms_uses_the_most_recent_real_center(self):
        self.now = 10.25
        self.hub.image(2, 10.23, 1, None)
        self.publish(target(2, 10.23))
        self.hub.take_people()
        bearing, = self.edge(3, 10.40)
        self.assertIsNone(bearing.xy)
        sweep = self.hub.loss_search(self.now)
        self.assertEqual((sweep.anchor, sweep.loss_cap, sweep.direction), ((1, 10.), 3, -1))
        self.assertIsNone(self.hub.exploration_support(self.now))

    def test_weak_or_stale_foreground_keeps_forward_withdrawn(self):
        weak = np.full((H, W), 2300, np.uint16)
        weak[41:64, 151:] = 1360
        self.edge(2, 10.12, depth=weak)
        self.hub.range(range_at(2, 10.12))
        self.assertIsNone(self.hub.take_people()[0].xy)
        for cap, stamp in enumerate((10.30, 10.9, 11.5, 12.1, 12.7), 3):
            self.edge(cap, stamp)
            self.assertEqual(self.hub.loss_search(self.now).anchor, (1, 10.))
        self.edge(8, 13.02, depth=self.depth)
        self.assertIsNone(self.hub.loss_search(self.now))
        self.now = 13.40
        self.hub.range(range_at(8, 13.02))
        self.assertIsNone(self.hub.take_people()[0].xy)
        self.assertEqual(self.hub.authority(), (1, None))
        self.edge(9, 13.43, depth=self.depth)
        self.hub.range(range_at(9, 13.43))
        self.assertIsNotNone(self.hub.take_people()[0].xy)
        self.assertEqual(self.hub.authority(), (1, OWNER))

    def test_expired_or_contradicted_continuity_requires_a_new_reliable_center(self):
        self.edge(2, 10.12, depth=self.depth)
        self.hub.range(range_at(2, 10.12))
        self.assertIsNotNone(self.hub.take_people()[0].xy)
        self.edge(3, 15.26, depth=self.depth)
        self.hub.range(range_at(3, 15.26))
        self.assertIsNone(self.hub.take_people()[0].xy)
        self.assertIsNone(self.hub.loss_search(self.now))

        self.now = 15.36
        self.hub.image(4, 15.34, 1, self.image)
        self.publish(target(4, 15.34))
        self.hub.take_people()
        self.edge(5, 15.45, depth=self.depth)
        self.hub.range(range_at(5, 15.45))
        self.assertIsNotNone(self.hub.take_people()[0].xy)
        self.now = 15.53
        self.hub.image(6, 15.51, 1, self.image)
        contradicted = target(6, 15.51)
        contradicted['target']['appearance_status'] = 'contradicted'
        self.publish(contradicted)
        self.hub.take_people()
        self.edge(7, 15.58, depth=self.depth)
        self.hub.range(range_at(7, 15.58))
        self.assertIsNone(self.hub.take_people()[0].xy)
        self.assertIsNone(self.hub.loss_search(self.now))

    def test_missing_rgb_and_unrelated_rejection_do_not_clear_recent_continuity(self):
        self.now = 10.12
        self.hub.image(2, 10.10, 1, None)
        placeholder = edge_target(2, 10.10)
        placeholder['target']['appearance_status'] = 'contradicted'
        self.publish(placeholder)
        self.hub.take_people()
        self.now = 10.20
        self.hub.image(3, 10.18, 1, self.image)
        other = target(3, 10.18)
        other['target'].update(track_id=9, appearance_status='rejected', detected=False)
        other['candidates'][0]['track_id'] = 9
        self.publish(other)
        self.hub.take_people()
        self.edge(4, 10.28, depth=self.depth)
        self.hub.range(range_at(4, 10.28))
        self.assertIsNotNone(self.hub.take_people()[0].xy)

    def test_real_legacy_contradictory_withdrawal_retires_only_the_active_binding(self):
        self.edge(2, 10.10, depth=self.depth)
        self.hub.range(range_at(2, 10.10))
        person, = self.hub.take_people()
        accepted = SimpleNamespace(target_stamp=person.exposure_s, search_anchor=None, target_id=OWNER)
        self.assertIsNone(self.hub.execution_interlock(self.now, 1, accepted))

        def withdraw(cap, stamp, *, session, kind, image):
            self.now = stamp+.02
            self.hub.image(cap, stamp, 1, image)
            event = target(cap, stamp)
            event['target'].update(session_id=session, binding=4, track_id=None, bbox=None,
                                   detected=False, status='searching', appearance_status='supported',
                                   withdrawal_kind=kind, last_seen_at=10.10,
                                   reason='candidate_rejected' if kind == 'contradiction' else 'candidate_unconfirmed')
            event['candidates'] = []
            self.publish(event)
            self.hub.take_people()

        withdraw(3, 10.14, session=2, kind='contradiction', image=self.image)
        self.assertIsNone(self.hub.execution_interlock(self.now, 1, accepted))
        withdraw(4, 10.18, session=1, kind='unconfirmed', image=self.image)
        self.assertIsNone(self.hub.execution_interlock(self.now, 1, accepted))
        withdraw(5, 10.22, session=1, kind='contradiction', image=None)
        self.assertIsNone(self.hub.execution_interlock(self.now, 1, accepted))
        self.edge(6, 10.26, depth=self.depth)
        self.hub.range(range_at(6, 10.26))
        current, = self.hub.take_people()
        accepted.target_stamp = current.exposure_s
        self.assertIsNone(self.hub.execution_interlock(self.now, 1, accepted))
        withdraw(7, 10.30, session=1, kind='contradiction', image=self.image)
        self.assertEqual(self.hub.execution_interlock(self.now, 1, accepted), 'edge_metric_unavailable')
        self.assertEqual(self.hub.execution_invalidation_at(accepted, 'edge_metric_unavailable'), 10.30)
        self.assertIsNone(self.hub.loss_search(self.now))

        self.edge(8, 10.34, depth=self.depth)
        self.hub.range(range_at(8, 10.34))
        self.assertIsNone(self.hub.take_people()[0].xy)
        self.now = 10.40
        self.hub.image(9, 10.38, 1, self.image)
        self.publish(target(9, 10.38))
        self.hub.take_people()
        self.assertIsNone(self.hub.authority()[1])

        new_owner = (1, 4, 8)
        self.now = 10.44
        self.hub.image(10, 10.42, 1, self.image)
        rebound = target(10, 10.42)
        rebound['target'].update(binding=4, track_id=8)
        rebound['candidates'][0]['track_id'] = 8
        self.publish(rebound)
        self.hub.take_people()
        self.edge(11, 10.46, depth=self.depth, owner=new_owner)
        self.hub.range(range_at(11, 10.46, binding=4))
        measured, = self.hub.take_people()
        self.assertIsNotNone(measured.xy)
        self.assertEqual(self.hub.authority(), (1, new_owner))
        self.assertIsNotNone(self.hub.execution_interlock(self.now, 1, accepted))

    def test_commitment_metadata_does_not_reauthorize_an_echo_or_ambiguous_owner(self):
        for index, case in enumerate(('echo', 'ambiguous', 'missing_prior_rgb', 'wrong_prior_binding')):
            with self.subTest(case=case):
                cap, stamp = 2+index*2, 12.+index
                prior = edge_target(cap, stamp)
                prior['target']['provisional'] = True
                if case == 'wrong_prior_binding':
                    prior['target']['binding'] = 2
                self.now = stamp+.02
                self.hub.image(cap, stamp, 1, None if case == 'missing_prior_rgb' else self.image)
                self.publish(dict(prior, reacquire={'provisional': True}))
                self.hub.take_people()

                current = stamp+.4
                deadline = stamp+5. if case == 'echo' else current+5.
                event = edge_target(cap+1, current)
                event['target']['review_origin_until'] = deadline
                review = dict(reason='supported_committed', provisional=False,
                    committed_review=dict(track_id=5, deadline=deadline, discontinuous_reacquisition=True,
                                          ambiguous_return=case == 'ambiguous', negative_count=0, mature=False),
                    learning_review=dict(binding=3, track_id=5, reason='reacquisition_learning_pending',
                                         positive_count=0))
                self.edge(cap+1, current, depth=self.depth, target=event['target'], reacquire=review)
                self.hub.range(range_at(cap+1, current))
                self.assertIsNone(self.hub.take_people()[0].xy)
                self.assertIsNone(self.hub.loss_search(self.now))
                self.assertIsNone(self.hub.authority()[1])

    def test_operator_pause_revokes_pending_same_cap_metric(self):
        self.edge(2, 10.1, depth=self.depth)
        self.hub.operator('gesture_paused')
        self.hub.operator(None)
        self.hub.range(range_at(2, 10.1))
        self.assertIsNone(self.hub.take_people()[0].xy)
        self.assertEqual(self.hub.authority(), (1, None))

    def test_new_gesture_can_confirm_a_clipped_visual_owner_before_range(self):
        self.assertTrue(self.hub.bind_camera(2, self.binding, lambda: 2, gesture_after=10.05))
        self.edge(2, 10.10, depth=self.depth, generation=2)
        self.assertIsNone(self.hub.authority()[1])
        self.hub.confirm_rebound_gesture(dict(accepted=True, reason='start_gesture_confirmed', owner=OWNER,
                                             captured_at=10.10, capture_id=2))
        self.assertEqual(self.hub.interlock(), 'gesture_identity_unconfirmed')
        self.hub.operator(None)
        self.hub.range(range_at(2, 10.10))
        self.assertIsNone(self.hub.take_people()[0].xy)
        self.assertIsNone(self.hub.authority()[1])
        self.edge(3, 10.20, depth=self.depth, generation=2)
        self.hub.range(range_at(3, 10.20))
        self.assertIsNotNone(self.hub.take_people()[0].xy)

    def test_consecutive_good_edge_metrics_keep_authority_until_an_actual_weak_verdict(self):
        self.edge(2, 10.10, depth=self.depth)
        self.hub.range(range_at(2, 10.10))
        first, = self.hub.take_people()
        first_route = SimpleNamespace(target_stamp=first.exposure_s, search_anchor=None, target_id=OWNER)
        self.edge(3, 10.20, depth=self.depth)
        self.assertIsNone(self.hub.route_interlock(self.now, 1, first_route))
        self.assertIsNone(self.hub.loss_search(self.now))
        self.hub.range(range_at(3, 10.20))
        second, = self.hub.take_people()
        self.assertGreater(second.exposure_s, first.exposure_s)
        self.assertIsNone(self.hub.execution_interlock(self.now, 1, first_route))

        weak = np.full((H, W), 2300, np.uint16)
        weak[41:64, 151:] = 1360
        second_route = SimpleNamespace(target_stamp=second.exposure_s, search_anchor=None, target_id=OWNER)
        self.edge(4, 10.27, depth=weak)
        self.edge(5, 10.33, depth=self.depth)
        self.assertIsNone(self.hub.route_interlock(self.now, 1, second_route))
        self.hub.range(range_at(4, 10.27))
        self.assertIsNone(self.hub.take_people()[0].xy)
        self.assertEqual(self.hub.execution_interlock(self.now, 1, second_route), 'edge_metric_unavailable')
        self.assertEqual(self.hub.loss_search(self.now).loss_cap, 5)
        self.hub.range(range_at(5, 10.33))
        self.assertIsNotNone(self.hub.take_people()[0].xy)


class FieldEdgeEvidenceTest(unittest.TestCase):
    def test_exact_scene_pixels_and_range(self):
        default = Path.home()/'Desktop'/'ATTUE'/'runs'/'run_20261123_172936_6bff8676'
        run = Path(os.environ.get('ATTUE_EDGE_RECORDING', default))
        if not (run/'scenes'/'index.jsonl').is_file():
            self.skipTest('indexed 17:29 field recording unavailable')
        unchanged = (641, 874, 887, 1435)
        seed_caps = (734, 1289, 1423)
        expected = {1028: ('valid', 1.379), 1041: ('valid', 1.371), 1076: ('valid', 1.370),
                    1112: ('mixed_torso_depth', None), 1192: ('overlapping_person_on_torso', None)}
        with (run/'events.jsonl').open() as stream:
            events = [json.loads(line) for line in stream]
        with (run/'scenes'/'index.jsonl').open() as stream:
            scenes = {row['cap']:row for row in map(json.loads, stream)
                      if row['cap'] in expected or row['cap'] in unchanged or row['cap'] in seed_caps}
        targets = {row['target']['capture_id']:row for row in events if row['event'] == 'target'}
        captures = {row['capture_id']:row for row in events if row['event'] == 'capture'}
        pairs = {(row['capture_generation'], row['source_monotonic']):row for row in events
                 if row['event'] == 'camera_registered_pair' and row['status'] == 'published'}
        ranges = {row['range']['capture_id']:row for row in events if row['event'] == 'range'}
        mount = next(row['config']['mount'] for row in events if row['event'] == 'attue_start')

        with (run/'vio_recording'/'gray_index.csv').open() as stream:
            gray_index = {int(row['capture_frame_id']):row for row in csv.DictReader(stream)}

        def read_original_gray(cap):
            if cap in scenes:
                return cv2.imread(str(run/'scenes'/f"{scenes[cap]['key']}-gray.png"), cv2.IMREAD_UNCHANGED)
            row = gray_index[cap]
            shape = int(row['height']), int(row['width'])
            self.assertEqual(float(row['pair_monotonic_s']), captures[cap]['captured_at'])
            self.assertEqual(int(row['camera_generation']), captures[cap]['camera_timing']['capture_generation'])
            with (run/'vio_recording'/'gray8.bin').open('rb') as stream:
                stream.seek(int(row['offset']))
                return np.frombuffer(stream.read(int(row['bytes'])), np.uint8).reshape(shape)

        def feed_cap(cap, prior):
            scene = scenes[cap]
            now = [0.]
            hub = LiveSensorHub(mount, lambda: now[0])
            hub.calibration(scene['binding'])
            hub.operator(None)
            generation, exposure = scene['camera_generation'], scene['color_exposure_s']
            for index, old_cap in enumerate(prior):
                event = targets[old_cap]
                now[0] = event['emitted_at']
                old_capture = captures[old_cap]
                hub.image(old_cap, old_capture['captured_at'], int(old_capture['camera_timing']['capture_generation']),
                          read_original_gray(old_cap))
                hub.target(event['target'], event['candidates'], event['correction'], event['reacquire'])
                hub.take_people()
                if index == 0:
                    self.assertIsNotNone(hub.authority()[1])

            event = targets[cap]
            now[0] = event['emitted_at']
            stem = run/'scenes'/scene['key']
            gray = cv2.imread(f'{stem}-gray.png', cv2.IMREAD_UNCHANGED)
            depth = cv2.imread(f'{stem}-depth-mm.png', cv2.IMREAD_UNCHANGED)
            hub.image(cap, exposure, generation, gray)
            hub.depth(exposure, generation, depth,
                      dict(pairs[(generation, exposure)], color_capture_monotonic=exposure,
                           depth_capture_monotonic=scene['depth_exposure_s'],
                           timestamp_source=captures[cap]['camera_timing']['timestamp_source']))
            hub.target(event['target'], event['candidates'], event['correction'], event['reacquire'])
            immediate, = hub.take_people()
            now[0] = ranges[cap]['emitted_at']
            hub.range(ranges[cap]['range'])
            ranged, = hub.take_people()
            return immediate, ranged

        for cap, (status, measured) in expected.items():
            with self.subTest(cap=cap):
                target_event = targets[cap]
                target_data = target_event['target']
                scene = scenes[cap]
                capture = captures[cap]
                range_event = ranges[cap]
                stamp = capture['captured_at']
                generation = int(capture['camera_timing']['capture_generation'])
                self.assertEqual((scene['camera_generation'], scene['color_exposure_s']), (generation, stamp))
                self.assertEqual((target_data['captured_at'], range_event['range']['sampled_at']), (stamp, stamp))
                self.assertEqual(scene['key'], f'{generation}-{cap}')
                self.assertIn((generation, stamp), pairs)
                previous_seen_at = target_event['candidates'][0]['previous_seen_at']
                previous = next(row['target'] for row in targets.values() if row['target']['captured_at'] == previous_seen_at)
                self.assertEqual(tuple(previous[key] for key in ('session_id','binding','track_id')),
                                 tuple(target_data[key] for key in ('session_id','binding','track_id')))
                self.assertTrue(previous['detected'] and not previous['provisional'])
                stem = run/'scenes'/scene['key']
                rgb = cv2.imread(f'{stem}-gray.png', cv2.IMREAD_UNCHANGED)
                depth = cv2.imread(f'{stem}-depth-mm.png', cv2.IMREAD_UNCHANGED)
                self.assertEqual((rgb.shape, rgb.dtype), (depth.shape, np.uint8))
                self.assertEqual(depth.dtype, np.uint16)
                geometry = camera_geometry(scene['binding'], depth.shape)
                observation = target_observation(depth, geometry, mount, target_event, range_event['range'],
                                                 edge_continuity=True)
                self.assertEqual(observation['target_status'], status)
                immediate, ranged = feed_cap(cap, (734,))
                self.assertIsNone(immediate.xy)
                if measured is not None:
                    self.assertEqual(observation['target_confidence'], 'edge_component_and_logged_range_agree')
                    self.assertAlmostEqual(observation['torso_z_m'], measured, places=3)
                    self.assertLess(observation['target_xy'][1], 0)
                    # The isolated seek lacks the intervening visual chain.
                    self.assertIsNone(ranged.xy)
                else:
                    self.assertIsNone(observation['target_xy'])
                    self.assertIsNone(ranged.xy)
        for cap in unchanged:
            with self.subTest(cap=cap):
                scene = scenes[cap]
                depth = cv2.imread(str(run/'scenes'/f"{scene['key']}-depth-mm.png"), cv2.IMREAD_UNCHANGED)
                geometry = camera_geometry(scene['binding'], depth.shape)
                for context in ({}, {'edge_continuity': True}):
                    point = target_observation(depth, geometry, mount, targets[cap], ranges[cap]['range'], **context)
                    self.assertEqual(point['target_status'], 'valid')
        immediate, ranged = feed_cap(641, (625, 634))
        self.assertIsNotNone(immediate.xy)
        self.assertIsNotNone(ranged.xy)
        immediate, ranged = feed_cap(1435, (1289, 1423))
        self.assertEqual(immediate.status, 'edge_commitment_waiting_for_range')
        self.assertIsNone(immediate.xy)
        scene = scenes[1435]
        depth = cv2.imread(str(run/'scenes'/f"{scene['key']}-depth-mm.png"), cv2.IMREAD_UNCHANGED)
        geometry = camera_geometry(scene['binding'], depth.shape)
        point = target_observation(depth, geometry, mount, targets[1435], ranges[1435]['range'], edge_continuity=True)
        self.assertEqual(ranged.xy, tuple(point['target_xy']))


if __name__ == '__main__':
    unittest.main()
