#!/usr/bin/env python3
"""Read-only live view of the gimbal kinematics (src/gimbal_control/gimbal_control/kinematics.py)
on the real gimbal: encoder angles + IMU A -> joint rates and the "virtual IMU B".

    python3 kin_view.py [--port 8081] [--calibration imu_a_calibration.yaml] [--log run.csv]

Open http://user-desktop.local:8081. NEVER MOVES A MOTOR: the only CAN frame it sends is
'relative 0 deg' (23 00 25 00 00 00 00 00), which reads the status and is checked before each send.
Do not run it together with gimbal_web.py / gimbal_home.py (same CAN adapter) or with imu_node
(same IMU A).

What it shows, all in deg and deg/s:
- q = [yaw, pitch, roll] from the encoders (motor IDs 1, 3, 2) and the joint rates q̇ (filtered
  derivative), and |cos(roll)|, the distance from the singularity (0 = singular).
- ω_G: IMU A gyro, calibrated, rotated into the robot frame B with ᴮR_A (ARCHITECTURE.md §5.3) and then into the gimbal base frame G (imu_a.GIMBAL_YAW_IN_B_DEG).
- q̇_ff = -J#_λ ω_G: what the joints would have to do to cancel the base rotation (eq. 10).
- ᶜω_C = ᴳR_Cᵀ (ω_G + J q̇): camera rate from IMU A and the encoders ("virtual IMU B").

Hand checks (motors limp, i.e. after a 12 V power cycle; hold the roll joint, it falls to -90 deg):
1. Base still, turn ONE joint by hand: only that joint's q̇ moves. Note the sign of each joint
   (yaw + = counter-clockwise from above; roll + = camera right side down; pitch + = ? , record it).
2. Base still, nothing moves: ω_G and ᶜω_C stay near 0 (gyro bias, noise).
3. Hold the CAMERA still (pointed at a far object) and rotate the BASE with the other hand:
   the joints turn, ω_G is large, but ᶜω_C must stay near 0 and q̇ ≈ q̇_ff. If ᶜω_C is large, the
   axis order, a joint sign, or ᴮR_A is wrong: try one axis at a time to find which.
Assumes the gimbal base frame equals the robot base frame B (yaw axis vertical, yaw 0 = forward).
"""
import argparse
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from imu_a import JOINT_SIGNS, NODE_OF, ImuA, DEFAULT_CALIBRATION  # noqa: E402  (also sets sys.path)
from gimbal_control.kinematics import PITCH, ROLL, YAW, GimbalKinematics  # noqa: E402

READ_ONLY_FRAME = (0x23, 0x00, 0x25, 0x00, 0, 0, 0, 0)   # relative 0 deg = status read
JOINTS = ('yaw', 'pitch', 'roll')


class CanReader:
    """Reads the three encoders with the status-only frame. Nothing else can be sent."""

    def __init__(self, interface, channel):
        import can
        self.can = can
        kw = {'bitrate': 1000000} if interface == 'slcan' else {}
        self.bus = can.Bus(interface=interface, channel=channel, **kw)
        self.missed = 0
        self.last_error = ''

    def read(self, node):
        data = READ_ONLY_FRAME
        assert data == READ_ONLY_FRAME          # read-only by construction
        while self.bus.recv(timeout=0) is not None:
            pass
        try:
            self.bus.send(self.can.Message(arbitration_id=0x600 + node, is_extended_id=False, data=list(data)))
        except self.can.CanError as e:
            # socketcan: with the 12 V off nothing acknowledges, the queue fills and send fails.
            # Report "no reply" and slow down; if it stays stuck after 12 V is back, replug the adapter.
            self.missed += 1
            self.last_error = str(e)
            time.sleep(0.5)
            return None
        self.last_error = ''
        end = time.monotonic() + 0.05
        while time.monotonic() < end:
            m = self.bus.recv(timeout=0.01)
            if m is not None and m.arbitration_id == 0x580 + node and m.data[0] == 0x2A:
                return int.from_bytes(bytes(m.data[1:4]), 'big', signed=True) / 100.0
        self.missed += 1
        return None

    def close(self):
        self.bus.shutdown()


class View:
    def __init__(self, can_reader, imu, kin, lam, rate, signs, tau, log_path):
        self.can, self.imu, self.kin, self.lam = can_reader, imu, kin, lam
        self.period, self.signs, self.tau = 1.0 / rate, np.asarray(signs, dtype=float), tau
        self.state = {'ok': False, 'msg': 'starting'}
        self.history = []
        self.log = open(log_path, 'w') if log_path else None
        if self.log:
            self.log.write('t,' + ','.join(f'{k}_{j}' for k in ('q', 'qd', 'wB', 'qff', 'wC')
                                           for j in ('0', '1', '2')) + '\n')
        threading.Thread(target=self.run, daemon=True).start()

    def read_q(self):
        q = np.zeros(3)
        for i in (YAW, PITCH, ROLL):
            deg = self.can.read(NODE_OF[i])
            if deg is None:
                why = f': {self.can.last_error} (12 V off? if it stays after 12 V is on, replug the CAN adapter)' \
                    if self.can.last_error else ' (12 V off?)'
                return None, f'no reply from motor ID {NODE_OF[i]} ({JOINTS[i]}){why}'
            q[i] = self.signs[i] * math.radians(deg)
        return q, ''

    def run(self):
        q_prev, t_prev, qd = None, None, np.zeros(3)
        t0 = time.monotonic()
        while True:
            start = time.monotonic()
            try:
                q, err = self.read_q()
            except Exception as e:      # keep the page alive and show the problem instead of freezing
                q, err = None, f'error: {e!r}'
            t = time.monotonic()
            omega = self.imu.omega_G() if self.imu else np.zeros(3)   # gimbal base frame G
            if q is None or omega is None:
                self.state = {'ok': False, 'msg': err or 'no IMU A samples'}
                q_prev = None
            else:
                if q_prev is not None:
                    dt = t - t_prev
                    a = dt / (self.tau + dt)                # first-order low-pass of the derivative
                    qd = (1 - a) * qd + a * (q - q_prev) / dt
                q_prev, t_prev = q, t
                qff = self.kin.feedforward_rates(q, omega, lam=self.lam)
                wC = self.kin.camera_rate_estimate(q, qd, omega)
                deg = np.degrees
                self.state = {'ok': True, 'msg': '', 'q': deg(q).tolist(), 'qd': deg(qd).tolist(),
                              'wB': deg(omega).tolist(), 'qff': deg(qff).tolist(), 'wC': deg(wC).tolist(),
                              'sing': self.kin.singularity_measure(q), 'missed': self.can.missed,
                              'imu': self.imu is not None}
                self.history = (self.history + [[round(t - t0, 3), float(np.linalg.norm(deg(omega))),
                                                 float(np.linalg.norm(deg(wC)))]])[-400:]
                if self.log:
                    row = [t - t0] + [x for k in ('q', 'qd', 'wB', 'qff', 'wC') for x in self.state[k]]
                    self.log.write(','.join(f'{x:.4f}' for x in row) + '\n')
            time.sleep(max(0.0, self.period - (time.monotonic() - start)))


PAGE = """<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Gimbal kinematics (read-only)</title>
<style>
body{margin:0;background:#111;color:#ddd;font-family:system-ui,sans-serif;padding:16px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;margin-bottom:12px}
td,th{padding:6px 12px;border-bottom:1px solid #333;text-align:right}th:first-child,td:first-child{text-align:left}
.big{font-size:20px}.bad{color:#f56565}.warn{color:#f6ad55}.good{color:#68d391}
canvas{background:#000;width:100%;max-width:900px;height:220px}
</style></head><body>
<h2>雲台運動學即時檢查（只讀，不會動馬達）</h2>
<p id="msg" class="warn"></p>
<table><tr><th></th><th>yaw</th><th>pitch</th><th>roll</th></tr>
<tr><td>關節角度 q (°)</td><td id="q0"></td><td id="q1"></td><td id="q2"></td></tr>
<tr><td>關節轉速 q̇ (°/s，編碼器)</td><td id="qd0"></td><td id="qd1"></td><td id="qd2"></td></tr>
<tr><td>抵消基座需要的 q̇_ff (°/s)</td><td id="qff0"></td><td id="qff1"></td><td id="qff2"></td></tr>
<tr><th></th><th>x</th><th>y</th><th>z</th></tr>
<tr><td>基座轉速 ω_G (°/s，IMU A)</td><td id="wB0"></td><td id="wB1"></td><td id="wB2"></td></tr>
<tr><td>相機轉速 ᶜω_C (°/s，虛擬 IMU B)</td><td id="wC0"></td><td id="wC1"></td><td id="wC2"></td></tr>
</table>
<p class="big">離奇異點 |cos roll| = <b id="sing"></b></p>
<p>灰線 |ω_G|（基座轉多快），綠線 |ᶜω_C|（相機轉多快）。測試 3：手扶住相機、轉基座，綠線應該貼近 0。</p>
<canvas id="c" width="900" height="220"></canvas>
<p style="font-size:13px;color:#999">CAN 沒回應次數 <span id="missed"></span></p>
<script>
const $=id=>document.getElementById(id), f=x=>(x>=0?'+':'')+x.toFixed(1);
async function poll(){
  try{
    const r=await (await fetch('/api/state')).json(), s=r.state;
    $('msg').textContent=s.ok?(s.imu?'':'沒有 IMU A（--no-imu）：ω_G 當作 0'):s.msg;
    if(s.ok){
      for(const k of ['q','qd','qff','wB','wC'])for(const i of [0,1,2])$(k+i).textContent=f(s[k][i]);
      $('sing').textContent=s.sing.toFixed(2);
      $('sing').className=s.sing<0.3?'bad':s.sing<0.6?'warn':'good';
      $('missed').textContent=s.missed;
      draw(r.history);
    }
  }catch(e){}
  setTimeout(poll,100);
}
function draw(h){
  const c=$('c'),x=c.getContext('2d'),W=c.width,H=c.height;x.clearRect(0,0,W,H);
  if(h.length<2)return;
  const t0=h[0][0],t1=h[h.length-1][0],m=Math.max(30,...h.map(p=>Math.max(p[1],p[2])));
  x.fillStyle='#777';x.fillText(m.toFixed(0)+' °/s',4,12);
  for(const [k,col] of [[1,'#888'],[2,'#68d391']]){
    x.strokeStyle=col;x.lineWidth=2;x.beginPath();
    h.forEach((p,i)=>{const X=(p[0]-t0)/Math.max(t1-t0,1e-3)*W,Y=H-p[k]/m*(H-16);i?x.lineTo(X,Y):x.moveTo(X,Y)});
    x.stroke();
  }
}
poll();
</script></body></html>""".encode()


def make_handler(view):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path in ('/', '/index.html'):
                body, ctype = PAGE, 'text/html; charset=utf-8'
            elif self.path == '/api/state':
                body, ctype = json.dumps({'state': view.state, 'history': view.history}).encode(), 'application/json'
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.wfile.write(body)
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=8081)
    p.add_argument('--interface', default='socketcan', help="'socketcan' (candleLight, default) or 'slcan'")
    p.add_argument('--channel', default='can0', help="'can0', or /dev/ttyACM0 with slcan")
    p.add_argument('--rate', type=float, default=50.0, help='Hz, encoder reads (3 motors per cycle)')
    p.add_argument('--axis-order', default='yaw_roll_pitch', choices=['yaw_roll_pitch', 'yaw_pitch_roll'])
    p.add_argument('--signs', type=float, nargs=3, default=list(JOINT_SIGNS), metavar=('YAW', 'PITCH', 'ROLL'),
                   help='+1/-1 per joint: motor angle -> joint angle (default 1 -1 1, measured 2026-12-04)')
    p.add_argument('--lam', type=float, default=0.01,
                   help='damping for the displayed q̇_ff only; not a chosen controller value')
    p.add_argument('--tau', type=float, default=0.05, help='s, low-pass of the encoder derivative')
    p.add_argument('--imu-bus', type=int, default=3)
    p.add_argument('--imu-address', type=lambda s: int(s, 0), default=0x4B)
    p.add_argument('--calibration', default=DEFAULT_CALIBRATION if os.path.exists(DEFAULT_CALIBRATION) else '',
                   help="imu_calibrate YAML ('' = uncalibrated gyro)")
    p.add_argument('--no-imu', action='store_true', help='encoders only (ω_G = 0)')
    p.add_argument('--log', default='', help='CSV file for all values (deg, deg/s)')
    a = p.parse_args()

    kin = GimbalKinematics(a.axis_order)
    imu = None if a.no_imu else ImuA(a.imu_bus, a.imu_address, a.calibration)
    reader = CanReader(a.interface, a.channel)
    view = View(reader, imu, kin, a.lam, a.rate, a.signs, a.tau, a.log)
    print(f'read-only kinematics view on http://0.0.0.0:{a.port}/ (axis order {a.axis_order})', flush=True)
    try:
        ThreadingHTTPServer(('0.0.0.0', a.port), make_handler(view)).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
        if view.log:
            view.log.close()


if __name__ == '__main__':
    main()
