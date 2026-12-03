"""Exercise import resolution and lock selection without a board or drivers."""
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from attue import legacy_runtime


PROJECT = Path(__file__).resolve().parents[1]


class LegacyRuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_explicit_selection_has_priority_over_pin_and_original_default(self):
        pin = self.root / ".legacy-runtime"
        with patch.dict(os.environ, {"ATTUE_LEGACY_ROOT": ""}):
            self.assertEqual(legacy_runtime.selected_root(self.root), legacy_runtime.DEFAULT_ROOT)
            pin.mkdir()
            self.assertEqual(legacy_runtime.selected_root(self.root), pin)
            override = self.root / "missing"
            os.environ["ATTUE_LEGACY_ROOT"] = str(override)
            self.assertEqual(legacy_runtime.selected_root(self.root), override)
            with self.assertRaises(FileNotFoundError):
                legacy_runtime.prepare_runtime(override)

    def test_shared_owner_is_acquired_only_for_distinct_trees(self):
        default = self.root / "v5"
        default.mkdir()
        acquire = Mock(return_value=nullcontext())
        with patch.object(legacy_runtime, "DEFAULT_ROOT", default):
            with legacy_runtime.shared_session_lock(default, acquire):
                acquire.assert_not_called()
            with legacy_runtime.shared_session_lock(self.root, acquire):
                acquire.assert_called_once_with(default / ".follow_session.lock")

    def make_runtime(self, paired=True, camera=True):
        sources = {
            "app_follow_worker.py": (
                "import os, sys\nfrom pathlib import Path\n"
                "RUNTIME_ROOT = Path('/wrong/shared/alias')\n"
                "def prepare_environment(camera):\n"
                "    sys.path.insert(0, str(RUNTIME_ROOT))\n    os.chdir(RUNTIME_ROOT)\n"
            ),
            "continuous_follow/__init__.py": "",
            "continuous_follow/hardware.py": (
                "class BoardInput:\n    def __init__(self" + (", *, camera_event_sink=None" if camera else "")
                + "): raise AssertionError('camera constructed')\n"
            ),
            "car_control_modular/__init__.py": "",
            "car_control_modular/motor_rtu.py": (
                "class RtuProtocolError(Exception): pass\n"
                "def dual_wheel_status_is_zero(words): pass\ndef _check_crc(words): pass\n"
            ),
            "car_control_modular/mssd_motor.py": (
                "class MotionWriteCancelled(Exception): pass\n"
                "class PivotPairTimeMismatch(MotionWriteCancelled): pass\n"
                "class MssdMotorBackend:\n    def send_targets(self"
                + (", *, pre_pair_check=None" if paired else "")
                + "): raise AssertionError('motor used')\n"
            ),
        }
        for name, source in sources.items():
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(source, encoding="utf8")

    def check(self):
        # A new process reflects the driver's import caches at actual startup.
        return subprocess.run(
            [sys.executable, "-B", "-c", "import sys; from pathlib import Path;"
             "from attue.legacy_runtime import prepare_runtime; prepare_runtime(Path(sys.argv[1]));"
             "print(Path.cwd(),sys.path[0],sep='\\n')", str(self.root)],
            cwd=PROJECT, capture_output=True, text=True, check=False,
        )

    def test_archived_worker_cannot_switch_cwd_or_imports_back_to_v5(self):
        self.make_runtime()
        checked = self.check()
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertEqual(checked.stdout.splitlines(), [str(self.root), str(self.root)])

    def test_missing_paired_or_camera_contract_fails_before_devices_are_constructed(self):
        for paired, camera, missing in ((False, True, "pre_pair_check"), (True, False, "camera_event_sink")):
            with self.subTest(missing=missing):
                self.make_runtime(paired=paired, camera=camera)
                checked = self.check()
                self.assertNotEqual(checked.returncode, 0)
                self.assertIn(missing, checked.stderr)
                self.assertIn(str(self.root), checked.stderr)


if __name__ == "__main__":
    unittest.main()
