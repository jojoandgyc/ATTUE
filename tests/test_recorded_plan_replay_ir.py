"""The replay's assumed clear IR sensor is independent, honest about time, and stoppable."""
import importlib.util
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

spec=importlib.util.spec_from_file_location('offline_recorded_plan_replay',Path(__file__).parents[1]/'scripts/replay_recorded_plans.py')
replay=importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class FakeClock:
    def __init__(self,t=0.):self.t=t
    def __call__(self):return self.t


class FakeStop:
    def __init__(self,clock):self.clock,self.stopped=clock,False
    def is_set(self):return self.stopped
    def set(self):self.stopped=True
    def wait(self,timeout):
        self.clock.t+=timeout
        return self.stopped


def test_phase_samples_use_real_sample_instants():
    clock=FakeClock();stop=FakeStop(clock);rows=[]
    hub=SimpleNamespace(infrared=lambda reason,stamp:rows.append((reason,stamp,clock())))
    replay.run_clear_ir(hub,stop,.1,.151,clock=clock)
    assert [r[1]for r in rows]==pytest.approx([.1,.15,.2,.25])
    assert all(reason is None and stamp==observed for reason,stamp,observed in rows)


def test_late_sensor_does_not_backdate_or_forge_missed_samples():
    clock=FakeClock(.2);stop=FakeStop(clock);rows=[]
    hub=SimpleNamespace(infrared=lambda reason,stamp:rows.append(stamp))
    replay.run_clear_ir(hub,stop,0.,.36,clock=clock)
    assert rows[0]==.2
    assert len(rows)==4
    assert all(b>a for a,b in zip(rows,rows[1:]))
    assert not any(stamp<.2 for stamp in rows)


def test_preexisting_stop_emits_no_heartbeat():
    clock=FakeClock();stop=FakeStop(clock);stop.set();rows=[]
    replay.run_clear_ir(SimpleNamespace(infrared=lambda *r:rows.append(r)),stop,.1,.5,clock=clock)
    assert rows==[]


def test_stop_callback_terminates_the_sensor_loop():
    clock=FakeClock();stop=FakeStop(clock);rows=[]
    def emit(kind,**data):
        if len(rows)==3:stop.set()
    replay.run_clear_ir(SimpleNamespace(infrared=lambda *r:rows.append(r)),stop,0.,1.,clock=clock,emit=emit)
    assert len(rows)==3
    assert clock()<.2


def test_real_thread_continues_when_the_producer_thread_is_idle():
    stop=threading.Event();rows=[];begin=time.monotonic()
    hub=SimpleNamespace(infrared=lambda reason,stamp:rows.append((reason,stamp,time.monotonic())))
    thread=threading.Thread(target=replay.run_clear_ir,args=(hub,stop,begin,.3))
    thread.start()
    try:
        time.sleep(.16)  # the replay producer can be blocked without starving this sensor
        assert len(rows)>=3
        assert all(reason is None and source<=received for reason,source,received in rows)
    finally:
        stop.set();thread.join(.3)
    assert not thread.is_alive()


def test_cleanup_interrupts_wait_before_the_first_sample():
    stop=threading.Event();rows=[]
    thread=threading.Thread(target=replay.run_clear_ir,args=(SimpleNamespace(infrared=lambda *r:rows.append(r)),
        stop,time.monotonic()+.5,1.))
    thread.start();stop.set();thread.join(.2)
    assert not thread.is_alive()
    assert rows==[]
