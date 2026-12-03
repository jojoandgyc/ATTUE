"""The operator terminal observes actual board events without touching hardware."""
import threading
import unittest

from attue.live_board import OperatorEvents


class Record:
    def __init__(self):
        self.rows = []
        self.closed = False

    def emit(self, event, **values):
        self.rows.append((event, values))

    def close(self):
        self.closed = True


def thumb(events, cap=112, owner=(1,1,1)):
    events.emit("gesture_command", capture_id=cap, owner=owner, gesture="Thumb_Up", action="resume")


def identity(events, cap=112, owner=(1,1,1), accepted=True):
    events.emit("gesture_identity_confirmation", capture_id=cap, owner=owner, accepted=accepted,
                reason="start_gesture_confirmed" if accepted else "start_target_changed_or_stale")


def motion(events, left=5, right=8, kind="speed", dispatched=True, acknowledged=True):
    events.emit("attue_write", left_rpm=left, right_rpm=right,
                receipt=dict(kind=kind, dispatched=dispatched, acknowledged=acknowledged))


class OperatorEventsTest(unittest.TestCase):
    def test_distinct_milestones_once_and_full_log(self):
        messages, record = [], Record()
        events = OperatorEvents(record, messages.append)
        thumb(events)
        identity(events, accepted=False)
        identity(events, owner=(1,2,1))
        identity(events)
        identity(events)
        motion(events, 0, 0)
        motion(events, kind="stop")
        motion(events, acknowledged=False)
        motion(events, dispatched=False)
        motion(events, -5, 8)
        motion(events)
        events.close()
        self.assertTrue(record.closed)
        self.assertEqual(len(record.rows), 11)
        self.assertEqual(len(messages), 2)
        self.assertIn("CAP112", messages[0])
        self.assertIn("等待可执行路线", messages[0])
        self.assertIn("双轮回执", messages[1])
        self.assertIn("左 -5、右 8", messages[1])

    def test_late_or_wrong_gesture_does_not_claim_pending_route(self):
        messages = []
        events = OperatorEvents(Record(), messages.append)
        identity(events)
        thumb(events, cap=111)
        events.emit("gesture_command", capture_id=112, owner=(1,1,1), gesture="Open_Palm", action="pause")
        motion(events, 0, 8)
        thumb(events)
        events.close()
        self.assertEqual(len(messages), 2)
        self.assertIn("运动指令", messages[0])
        self.assertIn("身份已确认", messages[1])
        self.assertNotIn("等待", messages[1])

    def test_slow_terminal_never_waits_on_the_emitter_or_shutdown(self):
        entered, release, finished = (threading.Event() for _ in range(3))
        def blocked(message):
            entered.set()
            release.wait(3.)
        events = OperatorEvents(Record(), blocked)
        def run():
            thumb(events)
            identity(events)
            if entered.wait(1.):
                motion(events)
                events.close()
                finished.set()
        producer = threading.Thread(target=run)
        producer.start()
        try:
            self.assertTrue(finished.wait(1.5))
        finally:
            release.set()
            producer.join()


if __name__ == "__main__":
    unittest.main()
