"""Select the board runtime used by this ATTUE process."""
from contextlib import nullcontext
from inspect import signature
import os
from pathlib import Path
import sys


DEFAULT_ROOT = Path("/home/topeet/Desktop/rk_car_runtime_module")


def selected_root(project):
    override = os.environ.get("ATTUE_LEGACY_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    pin = project / ".legacy-runtime"
    if pin.is_symlink() or pin.exists():
        return pin.resolve()
    return DEFAULT_ROOT


def prepare_runtime(root):
    root = root.resolve(strict=True)
    if not (root / "app_follow_worker.py").is_file():
        raise RuntimeError(f"ATTUE legacy runtime is missing app_follow_worker.py at {root}")
    sys.path.insert(0, str(root))
    import app_follow_worker as worker

    if Path(worker.__file__).resolve().parent != root:
        raise RuntimeError(f"ATTUE selected {root}, but app_follow_worker is loaded from {worker.__file__}")
    # The archived worker prepends RUNTIME_ROOT to sys.path and uses it as
    # cwd for relative model assets. Its original constant now points to V5.
    worker.RUNTIME_ROOT = root
    worker.prepare_environment("gemini335")
    try:
        from car_control_modular import mssd_motor
        from continuous_follow import hardware
        from . import pair_withdrawal

        for module in (mssd_motor, hardware):
            if Path(module.__file__).resolve().parents[1] != root:
                raise RuntimeError(f"selected {root}, but {module.__name__} is loaded from {module.__file__}")
        if "pre_pair_check" not in signature(mssd_motor.MssdMotorBackend.send_targets).parameters:
            raise RuntimeError("MssdMotorBackend.send_targets has no pre_pair_check")
        if "camera_event_sink" not in signature(hardware.BoardInput).parameters:
            raise RuntimeError("BoardInput has no camera_event_sink")
    except (ImportError, AttributeError, RuntimeError) as exc:
        raise RuntimeError(f"incompatible ATTUE legacy runtime at {root}: {exc}") from exc


def shared_session_lock(native_root, motor_ownership):
    """A directly launched shared runtime locks the session inside its own tree."""
    if DEFAULT_ROOT.is_dir() and not DEFAULT_ROOT.samefile(native_root):
        shared = DEFAULT_ROOT / ".follow_session.lock"
        native = native_root / ".follow_session.lock"
        if not (shared.exists() and native.exists() and shared.samefile(native)):
            return motor_ownership(shared)
    return nullcontext()
