"""Bounded ordinary parking on ATTUE's single LZ-30EMA wire owner."""
import math
import time

from continuous_follow.hardware import BoardMotor, MotorFeedbackRecovering
from car_control_modular.motor_rtu import MotorRtuGuard


PARKING_CURRENT_A = 5.
MAX_PARKING_HOLD_S = .5
PARK_STOP_REASONS = ("gesture_paused", "following_distance")
TIMED_PARK_REASON = "duration_elapsed"


def check_status_fragment_support():
    protocol = getattr(MotorRtuGuard, "STATUS_FRAGMENT_PROTOCOL", None)
    if protocol != "ordered_stop_fence_confirmed_stops_snapshot_v1":
        raise RuntimeError("Selected motor runtime requires ATTUE's scripts/rtu-status-fragment.patch")
    return protocol


class ParkingBoardMotor(BoardMotor):
    def open(self):
        check_status_fragment_support()
        super().open()
        self.backend._rtu_guard.recover_partial_status = True

    def __init__(self, parser, navigation, stopping, log, *, clock=time.monotonic):
        super().__init__(parser)
        # The native gesture startup clears and reads both currents before waiting.
        if self.config.parking_current_a != 0. or self.config.stop_mode != "emergency":
            raise ValueError("ATTUE parking requires 0 A startup and emergency STOP")
        self._navigation = navigation
        self._stopping = stopping
        self._events = log
        self._clock = clock
        self._park_armed = False
        self._park_owner = None
        self._park_until = 0.
        self._current_limit = None

    def _scope(self):
        nav = self._navigation
        if (self._stopping() or nav.error or nav.routes.error or self._stop_fault or self.feedback_recovery_active
                or self.communication_fault or self.backend.motion_write_fault
                or self.backend.parking_release_fault or self.backend._rtu_guard.rx_uncertain):
            return None
        # The ordinary gesture gate can mask a simultaneous IR veto.
        if nav.hub.infrared_interlock():
            return None
        return nav.motion_scope(self._clock())

    def _owner(self, reason):
        nav = self._navigation
        scope = self._scope()
        if scope is None:
            return None
        session, epoch, gate = scope
        if reason == "gesture_paused" and gate == reason:
            return reason, session, epoch
        if reason == TIMED_PARK_REASON and gate is None:
            route = nav.routes.latest()
            if route is None or route.segments or route.orderly_hold:
                return reason, session, epoch
        if reason == "following_distance" and gate is None:
            route = nav.routes.latest()
            if (route is not None and route.orderly_hold and route.mode == "follow"
                    and (route.session_id, route.epoch) == (session, epoch)
                    and self._clock() < nav.routes.execution_deadline(route)):
                return reason, session, epoch, route.target_session
        return None

    def _parking_fault(self, error):
        # A partial configuration write can leave one side at 5 A. Block every
        # future SPEED on this backend before trying STOP and volatile cleanup.
        self.backend.parking_release_fault = f"ATTUE parking: {type(error).__name__}: {error}"
        for action, operation in (
            ("stop", lambda: self.backend.send_stop("attue_parking_fault", mode="emergency")),
            ("clear", lambda: self.backend.set_parking_current(0., persist=False)),
        ):
            try:
                operation()
            except Exception as exc:
                self._events.emit("attue_parking_cleanup_failed", action=action, error=str(exc))
        self._park_owner = None

    def _release(self, reason):
        since = self._wire_sequence()
        try:
            self.backend.release_parking_current_only()
        except Exception as exc:
            self._parking_fault(exc)
            raise
        self._events.emit("attue_parking_current", phase="released", reason=reason,
                          current_a=0., t=self._clock(), transactions=self._wire_records(since))
        self._park_owner = None

    @property
    def parking_active(self):
        return self._park_owner is not None

    def _ordinary_resume(self, owner):
        scope = self._scope()
        if scope is None or scope[2] is not None:
            return False
        if owner[0] == "gesture_paused":
            return True
        if owner[0] != "following_distance":
            return False
        nav = self._navigation
        session, epoch, _ = scope
        route = nav.routes.latest()
        return (route is not None and route.segments and route.mode == "follow"
                and (session, epoch, route.target_session) == owner[1:]
                and (route.session_id, route.epoch) == (session, epoch)
                and self._clock() < nav.routes.execution_deadline(route))

    def service_parking(self):
        """Called between wire transactions, never during an exclusive link recovery."""
        owner = self._park_owner
        if owner is None or self.feedback_recovery_active:
            return
        if owner != self._owner(owner[0]):
            if not self._ordinary_resume(owner):
                self.backend.send_stop("attue_parking_owner_changed", mode="emergency")
            self._release("owner_changed")
        elif self._clock() >= self._park_until:
            self._release("elapsed")

    def _enter(self, owner):
        if self._current_limit is None:
            self._current_limit = float(self.backend.driver.read_register("max_output_current"))
        if not math.isfinite(self._current_limit) or self._current_limit < 0.:
            raise RuntimeError("invalid maximum motor output current")
        if self._current_limit < PARKING_CURRENT_A:
            self._park_armed = False
            self._events.emit("attue_parking_skipped", reason="insufficient_current_limit",
                              max_output_current_a=self._current_limit)
            return
        if self._owner(owner[0]) != owner:
            return
        self._park_armed = False
        since = self._wire_sequence()
        try:
            self.backend.set_parking_current(PARKING_CURRENT_A, persist=False)
            # STOP=1 is the board's field-tested ordinary 5 A stop. The initial
            # dual STOP was acknowledged before any parameter transaction.
            self.backend.send_stop("attue_parking_applied", mode="emergency")
        except Exception as exc:
            self._parking_fault(exc)
            raise
        applied = self._clock()
        self._park_owner = owner
        self._park_until = applied + MAX_PARKING_HOLD_S
        self._events.emit("attue_parking_current", phase="applied", reason=owner[0],
                          current_a=PARKING_CURRENT_A, t=applied, release_by=self._park_until,
                          stop_acknowledged=True, transactions=self._wire_records(since))
        self.service_parking()
        return True

    def begin_duration_parking(self):
        """The shutdown verifier calls this after terminal STOP and fresh dual status."""
        if self._park_armed:
            owner = self._owner(TIMED_PARK_REASON)
            if owner is not None:
                return self._enter(owner)
        return False

    def feedback(self):
        try:
            row = super().feedback()
        except MotorFeedbackRecovering:
            self._park_armed = False
            raise
        if row.get("recovery"):
            self._park_armed = False
        return row

    def write(self, intent):
        active = self._park_owner
        if self.feedback_recovery_active:
            self._park_armed = False
            return super().write(intent)
        if not intent.stop:
            if active is not None:
                self.service_parking()
                if self.parking_active:
                    self._release("speed_requested")
            # Native guards recheck telemetry and route authority after any
            # release I/O and again between the two speed writes.
            receipt = super().write(intent)
            if receipt["acknowledged"] and (intent.left_rpm or intent.right_rpm):
                self._park_armed = True
            return receipt

        changing_owner = active is not None and intent.reason != active[0]
        if changing_owner:
            self._last_stop_write_at = None  # Dispatch the replacement STOP immediately.
        receipt = super().write(intent)
        if changing_owner:
            self._release(intent.reason)
        elif receipt["acknowledged"] and self._park_armed and intent.reason in PARK_STOP_REASONS:
            owner = self._owner(intent.reason)
            if owner is not None:
                self._enter(owner)
        return receipt
