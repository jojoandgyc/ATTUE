"""Synthetic RGBD/loss -> actual local plan -> unchanged production dual writer.

The map/target observations here are explicitly synthetic. No field CAP is
relabelled. Only the low-level driver is timed/fake; BoardMotor.send/write and
MssdMotorBackend's precheck, paircheck, RIGHT->LEFT, ACK/partial/fault rollback
paths are production code. No device, serial, NPU or model is opened.
"""
import math
import logging
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import numpy as np

from attue.exploration_route import select_route
from attue.exploration_runtime import ExplorationWorker
from attue.live_mapping import MappingResult
from attue.live_planner import MEASURED_BODY
from attue.perception import GRID_SHAPE
import test_active_search_pipeline as active
from test_pair_feedback_schedule import (BoardMotor,MssdMotorBackend,MssdMotorConfig,
                                         MotionWriteCancelled,TimedDriver)
from test_perception import target

REAL_MONOTONIC=time.monotonic


class Clock:
    def __init__(self, source):self.source=source
    def __call__(self):return self.source()
    def advance(self, seconds):self.source.tick+=max(0.,seconds)/.05


class ZeroFeedbackDriver(TimedDriver):
    """Read-only synthetic zero wheel samples; commands do not fabricate motion."""
    def read_motor_status(self, side):
        self.record('status',side,None,.001)
        return SimpleNamespace(speed_rpm=0.,error_code=0)


class ObservedBoardMotor(BoardMotor):
    def write(self, intent):
        plan=self.executor.pending.plan if self.executor.pending is not None else None
        start=len(self.backend.driver.trace)
        receipt=super().write(intent)
        if receipt.get('acknowledged'):
            self.pair=intent.left_rpm,intent.right_rpm
            self.commands.append(dict(sequence=intent.sequence,stop=intent.stop,pair=self.pair,
                behavior=intent.behavior,reason=intent.reason,
                target_stamp=None if plan is None else plan.target_stamp,
                authority_stamp=None if plan is None else plan.authority_stamp,
                exploration_token=None if plan is None else plan.exploration_token,
                wire=self.backend.driver.trace[start:]))
        return receipt


@unittest.skipUnless((active.LEGACY/'continuous_follow/navigation_runtime.py').is_file(),
                     'pure board control classes required; no device fallback')
class ExplorationWireTest(unittest.TestCase):
    def fixture(self, *, world=True, loss=True):
        f=active.ActiveSearchPipelineTest();f.setUp()
        clock=Clock(f.clock)
        config=MssdMotorConfig(port='unused-offline',slave_id=1,baudrate=115200,timeout=.15,
            lib_dir='unused-offline',max_target=80,percent_limit=100,left_sign=-1,right_sign=1,
            forward_target_sign=-1,m1_is_left_wheel=True,exit_parking_mode_on_arm=False,
            stop_mode='emergency',stop_zero_delay_sec=0.,startup_parking_enabled=False)
        backend=MssdMotorBackend(config,logger=logging.getLogger('attue-test-exploration-wire'))
        backend.logger.disabled=True
        driver=ZeroFeedbackDriver(clock,.003)
        backend.driver=driver
        motor=ObservedBoardMotor.__new__(ObservedBoardMotor)
        motor.config=config;motor.backend=backend;motor._stopped=False
        motor._gesture_paused=False;motor._stop_fault=None;motor._last_status={}
        motor._last_stop_write_at=None;motor._last_write_receipt=None
        motor._feedback_recovery_active=False;motor._write_recovery_active=False
        motor.commands=[];motor.pair=(0,0);motor.executor=f.ctl
        f.motor=f.ctl.motor=motor
        f.ctl.cancel_error=MotionWriteCancelled
        guards=[]
        def guard(intent, pair_start=False):
            guards.append(dict(phase='pair_start' if pair_start else 'side',
                               sequence=intent.sequence,t=clock()))
            f.ctl.guard(intent,pair_start=pair_start)
        motor.motion_guard=guard;motor.motion_pair_guard=lambda intent:guard(intent,pair_start=True)
        f.driver=driver;f.backend=backend;f.guards=guards
        self.addCleanup(f.nav.close)
        worker=None
        if world:
            worker=ExplorationWorker(select_route,MEASURED_BODY,clock=f.clock).start()
            self.addCleanup(worker.close)
            f.nav.explorer=worker
        timer=patch('time.monotonic',clock)
        timer.start();self.addCleanup(timer.stop)
        # The source, hub and planner all see these synthetic exposure clocks.
        f.cycle(.5)
        if loss:
            f.cycle()
            if worker is not None:
                deadline=REAL_MONOTONIC()+5.
                while worker.latest() is None and REAL_MONOTONIC()<deadline:time.sleep(.002)
                self.assertIsNotNone(worker.latest(),worker.error)
                f.nav.step()
                f.hub.infrared(None,clock())
                f.ctl.feedback()  # actual BoardMotor status read via fake driver
                f.ctl.last_write=-math.inf  # force observed keepalive for the new waypoint
                f.ctl.tick()
        return f,worker

    def test_world_waypoint_reaches_both_actual_register_guards_and_ack_without_stop(self):
        f,worker=self.fixture()
        self.assertIsNone(f.hub.authority()[1])
        plan=f.nav.route.plan
        self.assertIsNotNone(plan.exploration_token)
        self.assertEqual(plan.target_stamp,10.)
        self.assertGreater(plan.authority_stamp,plan.target_stamp)
        commands=[r for r in f.motor.commands if r['exploration_token'] is not None]
        self.assertTrue(commands)
        command=commands[-1]
        self.assertFalse(command['stop'])
        wire=[r for r in command['wire'] if r['operation']=='speed']
        self.assertEqual([r['side'] for r in wire],['right','left'])
        self.assertTrue(all(r['value'] for r in wire))
        phases=[r['phase'] for r in f.guards if r['sequence']==command['sequence']]
        self.assertEqual(phases,['side','pair_start','side'])
        self.assertTrue(f.ctl.execution)
        self.assertIsNone(f.backend.motion_write_fault)
        self.assertFalse(any(r['operation']=='stop' for r in command['wire']))
        receipt=f.backend.last_speed_receipt
        self.assertIsNotNone(receipt)
        self.assertEqual((receipt.left_rpm,receipt.right_rpm),
                         (command['pair'][0],-command['pair'][1]))

    def test_pause_after_actual_right_ack_blocks_left_and_keeps_real_partial_fault(self):
        f,_=self.fixture()
        before=len(f.motor.commands);wire_start=len(f.driver.trace)
        f.clock.tick+=1
        f.hub.infrared(None,f.clock());f.ctl.feedback()
        f.ctl.last_write=-math.inf
        f.driver.after_right=lambda:f.hub.operator('gesture_paused')
        with self.assertRaises(MotionWriteCancelled) as got:
            f.ctl.tick()
        self.assertTrue(got.exception.partial)
        self.assertIn('gesture_paused',str(got.exception))
        self.assertIsNotNone(f.backend.motion_write_fault)
        self.assertIsNone(f.ctl.execution)
        self.assertEqual(len(f.motor.commands),before)
        wire=f.driver.trace[wire_start:]
        self.assertEqual([r['side'] for r in wire if r['operation']=='speed' and r['value']],['right'])
        self.assertEqual([r['side'] for r in wire if r['operation']=='stop'],['right','left'])
        self.assertIsNone(f.backend.last_speed_receipt)

    def test_actual_new_near_grid_revokes_world_hint_before_first_nonzero_register(self):
        f,_=self.fixture()
        wire_start=len(f.driver.trace)
        f.grid[:]=1
        self.assertEqual(f.cycle(),(0,0))
        self.assertEqual(f.nav.route.plan.action,'hold')
        self.assertIsNone(f.ctl.execution)
        after=f.driver.trace[wire_start:]
        self.assertFalse(any(r['operation']=='speed' and r['value'] for r in after))
        self.assertEqual([r['side'] for r in after if r['operation']=='stop'],['right','left'])

    def test_normal_follow_still_stops_at_camera_distance_1p4_with_or_without_world_worker(self):
        for world in (False,True):
            with self.subTest(world_worker=world):
                f,_=self.fixture(world=world,loss=False)
                self.assertGreater(min(f.motor.pair),0)
                self.assertEqual(f.nav.planner.follow_distance,1.4)
                self.assertIsNone(f.nav.route.plan.exploration_token)
                stamp=f.clock();f.cap+=1;us=round(stamp*1e6)
                f.hub.image(f.cap,stamp,1,f.image)
                timing=dict(capture_generation=1,source_monotonic=stamp,
                    color_capture_monotonic=stamp,depth_capture_monotonic=stamp,
                    timestamp_source='color:global,depth:global',color_device_us=us,depth_device_us=us)
                f.hub.depth(stamp,1,np.full_like(f.depth,1400),timing)
                event=target(f.cap,stamp)
                box=[.42,.2,.58,.8]
                event['target']['bbox']=box
                event['candidates'][0]['bbox']=box
                f.hub.target(event['target'],event['candidates'])
                f.hub.range(dict(capture_id=f.cap,session_id=1,binding=3,sampled_at=stamp,
                    roi_timestamp=stamp,source_bbox=event['target']['bbox'],
                    longitudinal_qualified=True,distance_m=1.4))
                f.hub.infrared(None,stamp)
                f.mapper.result=MappingResult(f.cap,1,1,us,us,stamp,stamp,stamp,
                    (0.,0.,0.),(0.,0.,0.),'tracking','estimated',60,.1,.1,
                    f.grid,f.grid,np.zeros(GRID_SHAPE,bool))
                f.nav.step();f.ctl.feedback();f.ctl.tick()
                self.assertEqual(f.nav.route.plan.reason,'following_distance')
                self.assertIsNone(f.nav.route.plan.exploration_token)
                self.assertEqual(f.motor.pair,(0,0))
                self.assertTrue(f.motor.commands[-1]['stop'])


if __name__=='__main__':unittest.main()
