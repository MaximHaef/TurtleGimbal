"""GimbalMotors with the simulated bus of test_jc2804 (no hardware)."""
import math

import pytest

from test_jc2804 import FakeBus, jc, no_sleep  # noqa: F401  (stand-in for python-can, fixture)

from gimbal_control.motors import GimbalMotors

IDS, SIGNS = (1, 3, 2), (1.0, -1.0, 1.0)        # yaw, pitch, roll as on the hardware


def test_enable_returns_joint_angles_with_turn_offset_and_signs():
    bus = FakeBus({1: 365.0, 2: -3.0, 3: 4.0})          # yaw one turn off, as after a power cycle
    q = GimbalMotors(bus, IDS, SIGNS, math.radians(15)).enable()
    assert [math.degrees(a) for a in q] == pytest.approx([5.0, -4.0, -3.0])
    assert all(bus.enabled.values())


def test_command_converts_setpoints_to_motor_degrees():
    bus = FakeBus({1: 365.0, 2: 0.0, 3: 0.0})
    m = GimbalMotors(bus, IDS, SIGNS, math.radians(15))
    m.enable()
    out = m.command([math.radians(7.0), math.radians(2.0), 0.0], [0, 1])
    assert bus.pos[1] == pytest.approx(367.0) and bus.pos[3] == pytest.approx(-2.0)
    assert math.degrees(out[0]) == pytest.approx(7.0) and math.degrees(out[1]) == pytest.approx(2.0)
    assert 2 not in out


def test_command_aborts_without_reply():
    bus = FakeBus({1: 0.0, 2: 0.0, 3: 0.0})
    m = GimbalMotors(bus, IDS, SIGNS, math.radians(15))
    m.enable()
    bus.dead.add(1)
    with pytest.raises(jc.Abort):
        m.command([0.1, 0.0, 0.0], [0])


def test_command_aborts_on_a_large_follow_error():
    bus = FakeBus({1: 0.0, 2: 0.0, 3: 0.0})
    m = GimbalMotors(bus, IDS, SIGNS, math.radians(15))
    m.enable()
    bus.enabled[1] = False                               # the motor no longer follows its target
    with pytest.raises(jc.Abort):
        m.command([math.radians(20.0), 0.0, 0.0], [0])
