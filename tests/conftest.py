"""Offline regressions provide their own serial transports."""
from importlib.util import find_spec
from unittest.mock import patch

import pytest


@pytest.fixture(scope="session", autouse=True)
def forbid_board_serial():
    if find_spec("serial") is None:
        yield
        return

    # Block the transport below both motion adapters, including future subclasses.
    # An accidentally unmocked driver must fail before opening a device.
    import serial
    with patch.object(serial.Serial, "open", side_effect=AssertionError(
            "physical serial access from an offline ATTUE test")):
        yield
