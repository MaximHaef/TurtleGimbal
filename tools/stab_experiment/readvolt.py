import sys, time
sys.path.insert(0, '/home/user/TurtleGimbal/src/gimbal_control')
from gimbal_control import jc2804 as jc
bus = jc.open_bus()
for node in (1, 2, 3):
    with jc.BUS_LOCK:
        while bus.recv(timeout=0) is not None: pass
        bus.send(jc.can.Message(arbitration_id=0x600 + node, is_extended_id=False, data=[0x4B, 0, 0x04, 0, 0, 0, 0, 0]))
        end = time.monotonic() + 0.2; got = []
        while time.monotonic() < end:
            m = bus.recv(timeout=0.02)
            if m is not None and m.arbitration_id == 0x580 + node: got.append(bytes(m.data).hex(' '))
    print(jc.NAMES[node], got)
bus.shutdown()
