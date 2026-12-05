"""Tests for the JC2804 CAN driver with a simulated bus (no hardware)."""
import sys
import types

try:
    import can  # noqa: F401
except ImportError:  # python-can is on the gimbal Pi; a minimal stand-in elsewhere
    stub = types.ModuleType('can')

    class Message:
        def __init__(self, arbitration_id=0, is_extended_id=False, data=()):
            self.arbitration_id, self.is_extended_id, self.data = arbitration_id, is_extended_id, bytes(data)

    class CanError(Exception):
        pass

    stub.Message, stub.CanError, stub.Bus = Message, CanError, None
    sys.modules['can'] = stub

import pytest

from gimbal_control import jc2804 as jc


def reply(node, pos_deg):
    raw = int(round(pos_deg * 100)).to_bytes(3, 'big', signed=True)
    return jc.can.Message(arbitration_id=0x580 + node, data=[0x2A, *raw, 0, 0, 0, 0])


class FakeBus:
    """Motors that answer every command with their position; absolute targets are reached at once
    (only when enabled, like the real motors). `dead` motors never answer."""

    def __init__(self, positions, dead=(), tx_full=False):
        self.pos = dict(positions)
        self.enabled = {n: False for n in positions}
        self.dead = set(dead)
        self.tx_full = tx_full
        self.sent = []
        self.rx = []

    def send(self, msg):
        if self.tx_full:
            raise jc.can.CanError('No buffer space available')
        node = msg.arbitration_id - 0x600
        data = list(msg.data)
        self.sent.append((node, data))
        if node in self.dead:
            return
        if data == jc.CLOSED_LOOP:
            self.enabled[node] = True
        elif data[:4] == [0x23, 0x00, 0x23, 0x00] and self.enabled[node]:
            self.pos[node] = int.from_bytes(bytes(data[4:8]), 'big', signed=True) / 100.0
        self.rx.append(reply(node, self.pos[node]))

    def recv(self, timeout=None):
        return self.rx.pop(0) if self.rx else None


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    # Replace only the driver's view of `time` (patching time.sleep itself would change it everywhere).
    import time as real_time
    monkeypatch.setattr(jc, 'time', types.SimpleNamespace(sleep=lambda s: None, monotonic=real_time.monotonic))


def test_absolute_frame_encodes_signed_hundredths_big_endian():
    assert jc.absolute(12.34) == [0x23, 0x00, 0x23, 0x00, 0x00, 0x00, 0x04, 0xD2]
    assert jc.absolute(-0.01) == [0x23, 0x00, 0x23, 0x00, 0xFF, 0xFF, 0xFF, 0xFF]
    assert jc.relative_zero() == [0x23, 0x00, 0x25, 0x00, 0, 0, 0, 0]


def test_parse_position_int24_signed():
    assert jc.parse_position(reply(1, 350.0).data) == pytest.approx(350.0)
    assert jc.parse_position(reply(1, -91.27).data) == pytest.approx(-91.27)
    assert jc.parse_position(bytes([0x2B, 0, 0, 0])) is None
    assert jc.parse_position(bytes([0x2A])) is None


def test_send_ignores_other_nodes_and_stale_frames():
    bus = FakeBus({1: 10.0, 2: 20.0})
    bus.rx.append(reply(2, 99.0))            # stale frame in the queue: flushed before sending
    assert jc.read(bus, 1) == pytest.approx(10.0)
    assert bus.sent == [(1, jc.relative_zero())]


def test_send_returns_none_without_reply_or_with_full_tx_queue():
    assert jc.read(FakeBus({1: 0.0}, dead={1}), 1) is None
    assert jc.read(FakeBus({1: 0.0}, tx_full=True), 1) is None


@pytest.mark.parametrize('pos, offset, angle', [
    (0.3, 0.0, 0.3), (350.0, 360.0, -10.0), (367.0, 360.0, 7.0), (-185.0, -360.0, 175.0), (179.0, 0.0, 179.0)])
def test_turn_offset_and_joint_angle(pos, offset, angle):
    assert jc.turn_offset(pos) == offset
    assert jc.joint_angle(pos) == pytest.approx(angle)


def test_joint_angle_none():
    assert jc.joint_angle(None) is None


def test_enable_hold_preloads_target_before_closed_loop():
    bus = FakeBus({2: -75.0})
    assert jc.enable_hold(bus, 2) == pytest.approx(-75.0)
    cmds = [d for n, d in bus.sent]
    assert cmds[:4] == [jc.relative_zero(), jc.absolute(-75.0), jc.CLOSED_LOOP, jc.absolute(-75.0)]
    assert bus.pos[2] == pytest.approx(-75.0)


def test_enable_hold_aborts_without_reply():
    with pytest.raises(jc.Abort, match='roll: no reply'):
        jc.enable_hold(FakeBus({2: 0.0}, dead={2}), 2)


def test_home_goes_the_short_way_when_one_turn_off():
    bus = FakeBus({1: 350.0})                # yaw at -10 deg reported as 350 after a power cycle
    assert jc.home(bus, 1, speed=30.0, log=lambda s: None)
    assert bus.pos[1] == pytest.approx(360.0)
    targets = [int.from_bytes(bytes(d[4:8]), 'big', signed=True) / 100 for n, d in bus.sent if d[:4] == [0x23, 0, 0x23, 0]]
    assert min(targets) >= 350.0 - 1e-9 and max(targets) <= 360.0 + 1e-9   # never via 0
    steps = abs(targets[-1] - targets[1]) / (30.0 * jc.STEP_PERIOD)
    assert steps == pytest.approx(len(targets) - 2, abs=1)                 # 0.6 deg per step at 30 deg/s


def test_ramp_stops_on_event():
    import threading
    bus = FakeBus({3: 0.0})
    jc.enable_hold(bus, 3)
    stop = threading.Event()
    stop.set()
    with pytest.raises(jc.Abort, match='pitch: stopped'):
        jc.ramp(bus, 3, 0.0, 10.0, 30.0, stop)


def test_ramp_aborts_when_motor_does_not_follow():
    bus = FakeBus({3: 0.0})                  # never enabled: targets are not reached
    with pytest.raises(jc.Abort, match='pitch: at 0.00 deg but target'):
        jc.ramp(bus, 3, 0.0, 30.0, 60.0)
