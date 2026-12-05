#!/usr/bin/env python3
"""Local web page for the gimbal: live camera stream, motor positions and a homing button.

    python3 ~/gimbal_can/gimbal_web.py [--port 8080]

Open http://user-desktop.local:8080 on the same network. No password: anyone on the network
who knows the address can move the gimbal, so stop it when not in use. Do not run it together
with cam_stream.py (both use the camera and port 8080) or with gimbal_home.py (both use the CAN
adapter).
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

sys.path.append(os.path.expanduser('~/camera_test'))  # fallback; cam_stream.py normally sits next to this file
from cam_stream import Camera  # noqa: E402
import pkg_path  # noqa: E402,F401  (makes gimbal_control importable)
from gimbal_control import jc2804 as gh  # noqa: E402
import tag_track                # noqa: E402
import imu_stab                 # noqa: E402  (imports gimbal_control via imu_a)
from imu_a import DEFAULT_CALIBRATION, ImuA  # noqa: E402

MAX_FPS = 15.0          # frames processed per second (--fps)
DETECT_SCALE = 0.5      # tag search on a half-size image (--detect-scale); 1.0 = full size
cv2.setNumThreads(2)    # leave CPU for the CAN thread and the system; less heat


def cpu_temp():
    try:
        with open('/sys/class/thermal/thermal_zone0/temp') as f:
            return round(int(f.read()) / 1000.0, 1)
    except (OSError, ValueError):
        return None

PAGE = """<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Gimbal</title>
<style>
body{margin:0;background:#111;color:#ddd;font-family:system-ui,sans-serif}
/* Stream on the left stays put; only the control panel on the right scrolls. */
main{display:flex;gap:16px;padding:16px;height:100vh;box-sizing:border-box}
.view{flex:1 1 auto;min-width:0;display:flex;justify-content:center;align-items:flex-start}
.frame{position:relative;max-width:100%}
.frame img{display:block;max-width:100%;max-height:calc(100vh - 32px);background:#000}
.h,.v{position:absolute;background:rgba(0,255,0,.6);pointer-events:none}
.h{left:0;right:0;top:50%;height:1px}.v{top:0;bottom:0;left:50%;width:1px}
.panel{flex:0 0 340px;overflow-y:auto;padding-right:8px}
@media (max-width:900px){main{flex-direction:column;height:auto}.panel{flex:none;overflow:visible}
.view{position:sticky;top:0;z-index:1;background:#111}}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:6px;border-bottom:1px solid #333;text-align:left}td.n{text-align:right}
button{font-size:16px;padding:10px 16px;margin:6px 6px 0 0;border:0;border-radius:6px;cursor:pointer}
#home{background:#2b6cb0;color:#fff}#stop{background:#c53030;color:#fff}
button:disabled{opacity:.4;cursor:default}
input{width:60px;font-size:16px}
pre{background:#000;padding:8px;height:200px;overflow:auto;font-size:12px;white-space:pre-wrap}
.warn{color:#f6ad55;font-size:13px}
</style></head><body><main>
<div class="view"><div class="frame"><img src="/stream.mjpg"><div class="h" id="h"></div><div class="v" id="v"></div></div></div>
<div class="panel">
<h3>馬達位置</h3>
<table><tr><th>軸</th><th>ID</th><th>角度</th></tr>
<tr><td>yaw</td><td>1</td><td class="n" id="p1">-</td></tr>
<tr><td>roll</td><td>2</td><td class="n" id="p2">-</td></tr>
<tr><td>pitch</td><td>3</td><td class="n" id="p3">-</td></tr></table>
<h3>AprilTag</h3>
<table><tr><td>ID</td><td class="n" id="tid">-</td></tr>
<tr><td>水平偏移 dx（往右 +）</td><td class="n" id="tdx">-</td></tr>
<tr><td>垂直偏移 dy（往上 +）</td><td class="n" id="tdy">-</td></tr>
<tr><td>邊長</td><td class="n" id="tsz">-</td></tr>
<tr><td>畫面 / 偵測</td><td class="n" id="tfps">-</td></tr>
<tr><td>Pi 溫度</td><td class="n" id="temp">-</td></tr></table>
<p>狀態：<b id="mode">-</b></p>
<button id="stop" style="width:100%">停止</button>
<h3>歸零</h3>
速度 <input id="speed" type="number" min="1" max="60" value="30"> °/s<br>
<button id="home">歸零（roll → pitch → yaw）</button>
<h3>追蹤 AprilTag</h3>
<button id="cal">① 校正方向</button> <span id="calst"></span><br>
增益 <input id="gain" type="number" min="0.05" max="0.8" step="0.05" value="0.4"><br>
<button id="track">② 開始追蹤</button>
<h3>IMU 穩定（只用 IMU A，沒有相機回授）</h3>
<label><input type="checkbox" id="ax_yaw" checked style="width:auto"> yaw ±</label><input id="lim_yaw" type="number" min="5" max="90" value="45">°<br>
<label><input type="checkbox" id="ax_pitch" style="width:auto"> pitch ±</label><input id="lim_pitch" type="number" min="5" max="45" value="30">°<br>
<label><input type="checkbox" id="ax_roll" style="width:auto"> roll ±</label><input id="lim_roll" type="number" min="5" max="30" value="20">°<br>
最快 <input id="srate" type="number" min="5" max="90" value="60"> °/s<br>
<label><input type="checkbox" id="vision" style="width:auto"> 加上 tag 影像反饋（yaw/pitch，要先「① 校正方向」）</label><br>
影像增益 <input id="vgain" type="number" min="0.05" max="0.8" step="0.05" value="0.2"><br>
<label><input type="checkbox" id="hold_only" style="width:auto"> 對照組：馬達全部撐住不動，只記錄（AprilTag 驗證用）</label><br>
<button id="stab">開始 IMU 穩定</button>
<p class="warn">停止後馬達會撐在目前位置。緊急停止：斷 12V。</p>
<label><input type="checkbox" id="cross" checked style="width:auto"> 顯示十字線</label>
<h3>紀錄</h3><pre id="log"></pre>
</div></main>
<script>
const $=id=>document.getElementById(id);
$('cross').onchange=e=>{$('h').style.display=$('v').style.display=e.target.checked?'':'none'};
$('home').onclick=async()=>{
  const s=Number($('speed').value);
  if(!confirm(`雲台會一顆一顆轉回 0°（速度 ${s}°/s）。\\n確認轉動範圍內沒有手和線？`))return;
  const r=await fetch('/api/home',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({speed:s})});
  if(!r.ok)alert(await r.text());
};
$('stop').onclick=()=>fetch('/api/stop',{method:'POST'});
async function post(url,body){
  const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
  if(!r.ok)alert(await r.text());
}
$('cal').onclick=()=>{
  if(!confirm('把 tag 固定在鏡頭前、靠近十字中心，不要再動它。\\n雲台會：yaw 轉 +5° 再轉回，然後 pitch 轉 +5° 再轉回。\\n確認轉動範圍內沒有手和線？'))return;
  post('/api/calibrate');
};
$('track').onclick=()=>{
  const g=Number($('gain').value);
  if(!confirm(`雲台會跟著 tag 轉（yaw ±90°、pitch ±45° 以內），直到按「停止」。\\n確認轉動範圍內沒有手和線？`))return;
  post('/api/track',{gain:g});
};
$('stab').onclick=()=>{
  const names=['yaw','pitch','roll'],axes=names.filter(n=>$('ax_'+n).checked);
  if(!axes.length){alert('至少勾一軸');return;}
  const limits={};for(const n of names)limits[n]=Number($('lim_'+n).value);
  const r=Number($('srate').value);
  const held=names.filter(n=>!axes.includes(n));
  if($('hold_only').checked){
    if(!confirm('對照組：三軸都撐在目前位置不動，只記錄 IMU A 和 tag，直到按「停止」。先歸零。'))return;
    post('/api/stabilize',{axes:axes,limits:limits,max_rate:r,hold_only:true});return;
  }
  const vg=$('vision').checked?Number($('vgain').value):0;
  if(!confirm(`會動：${axes.map(n=>n+' ±'+limits[n]+'°').join('、')}，最快 ${r}°/s。
撐住不動：${held.join('、')||'無'}。${vg?`\\n加上 tag 影像反饋，增益 ${vg}。`:''}
直到按「停止」。先歸零。確認轉動範圍內沒有手和線？`))return;
  post('/api/stabilize',{axes:axes,limits:limits,max_rate:r,vision_gain:vg});
};
const MODES={homing:'歸零中',calibrating:'校正中',tracking:'追蹤中',stabilizing:'IMU 穩定中'};
async function poll(){
  try{
    const s=await (await fetch('/api/status')).json();
    for(const id of [1,2,3]){const p=s.positions[id];$('p'+id).textContent=p==null?'無回應':p.toFixed(2)+'°'}
    const g=s.tag;
    $('tid').textContent=g?g.id:'沒看到';
    $('tdx').textContent=g?(g.dx>0?'+':'')+g.dx.toFixed(0)+' px':'-';
    $('tdy').textContent=g?(g.dy>0?'+':'')+g.dy.toFixed(0)+' px':'-';
    $('tsz').textContent=g?g.side_px.toFixed(0)+' px':'-';
    $('tfps').textContent=s.fps.toFixed(1)+' fps / '+s.detect_ms.toFixed(0)+' ms';
    $('temp').textContent=s.temp==null?'-':s.temp.toFixed(0)+' °C'+(s.temp>=80?'（過熱降頻）':s.temp>=70?'（偏熱）':'');
    $('temp').style.color=s.temp>=80?'#f56565':s.temp>=70?'#f6ad55':'';
    $('home').disabled=$('cal').disabled=$('stab').disabled=s.busy;
    $('track').disabled=s.busy||!s.calibrated;
    $('mode').textContent=s.mode?MODES[s.mode]:'待命';
    $('calst').textContent=s.calibrated?'已校正':'尚未校正';
    const t=s.log.join('\\n');if($('log').textContent!==t){$('log').textContent=t;$('log').scrollTop=1e9}
  }catch(e){}
  setTimeout(poll,500);
}
poll();
</script></body></html>
""".encode()


class TagCamera(Camera):
    """Camera that also finds AprilTags (tag36h11) and draws them on the streamed frame.

    `self.tag` is the largest tag in the last frame: id, centre (cx, cy in image pixels, y down),
    offset from the image centre (dx + = right, dy + = up on the screen, as the user asked),
    side length in pixels; None if no tag.
    """

    def __init__(self, device, width, height, rotate):
        self.tag = None
        self.seq = 0            # +1 per processed frame, so the tracker acts once per frame
        self.tag_stamp = 0.0
        self.latest = None      # (frame, monotonic time grabbed) from the reader thread
        self.want = threading.Event()   # detector asks the reader for the next frame
        self.ready = threading.Event()  # reader has put that frame in self.latest
        self.detect_ms = 0.0
        self.tag_csv = None     # open file while a stabilisation run logs tags (AprilTag check)
        self.tag_csv_lock = threading.Lock()
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self.params = cv2.aruco.DetectorParameters_create()
        super().__init__(device, width, height, rotate)

    def detect(self, frame, stamp):
        t = time.monotonic()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if DETECT_SCALE != 1.0:     # find the tag on a smaller image (much less CPU), report full-size px
            gray = cv2.resize(gray, None, fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)
        corners = [c / DETECT_SCALE for c in corners]
        self.detect_ms = (time.monotonic() - t) * 1000.0
        h, w = frame.shape[:2]
        cx0, cy0 = w / 2.0, h / 2.0
        best = None
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                pts = c.reshape(4, 2)
                side = float(np.mean([np.linalg.norm(pts[k] - pts[(k + 1) % 4]) for k in range(4)]))
                cx, cy = pts.mean(axis=0)
                cv2.polylines(frame, [pts.astype(np.int32)], True, (0, 255, 255), 2)
                cv2.circle(frame, (int(cx), int(cy)), 4, (0, 0, 255), -1)
                cv2.putText(frame, f'id {int(i)}', (int(pts[0][0]), int(pts[0][1]) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                if best is None or side > best['side_px']:
                    best = {'id': int(i), 'cx': round(float(cx), 1), 'cy': round(float(cy), 1),
                            'dx': round(float(cx - cx0), 1), 'dy': round(float(cy0 - cy), 1),
                            'side_px': round(side, 1)}
        if best is not None:
            cv2.line(frame, (int(cx0), int(cy0)), (int(best['cx']), int(best['cy'])), (0, 0, 255), 2)
            cv2.putText(frame, f'dx {best["dx"]:+.0f}  dy {best["dy"]:+.0f} px', (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        self.tag = best
        self.tag_stamp = stamp  # when the frame was read, for the tracker's settle check
        with self.tag_csv_lock:
            if self.tag_csv is not None:
                row = [f'{stamp:.4f}', str(w), str(h)]
                if best is None:
                    row += [''] * 9
                else:
                    pts = next(c.reshape(4, 2) for c, i in zip(corners, ids.ravel()) if int(i) == best['id'])
                    row += [str(best['id'])] + [f'{v:.2f}' for v in pts.ravel()]
                self.tag_csv.write(','.join(row) + '\n')
        self.seq += 1           # last: the tracker reads tag/tag_stamp as soon as seq changes

    def log_tags(self, path):
        """Start (path) or stop (None) writing one row per processed frame: tm = monotonic time
        the frame was grabbed, image size, id and the 4 corners (px) of the largest tag."""
        with self.tag_csv_lock:
            if self.tag_csv is not None:
                self.tag_csv.close()
                self.tag_csv = None
            if path:
                self.tag_csv = open(path, 'w')
                self.tag_csv.write('tm,w,h,id,x0,y0,x1,y1,x2,y2,x3,y3\n')

    def reopen(self):
        """The USB camera can drop and come back under another /dev/videoN: find it again."""
        self.cap.release()
        device = find_camera()
        print(f'{time.strftime("%H:%M:%S")}  camera lost, reopening {device}', flush=True)
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _reader(self):
        """Take every frame off the camera queue without decoding it (grab), and decode only
        the one the detector asks for (retrieve). Decoding frames that are then thrown away
        cost CPU; leaving frames in the driver queue instead made the detector see old frames
        and the tracking overshoot."""
        last_frame = time.monotonic()
        while True:
            if not self.cap.grab():
                if time.monotonic() - last_frame > 2.0:
                    self.reopen()
                    last_frame = time.monotonic()
                time.sleep(0.2)
                continue
            last_frame = time.monotonic()
            if self.want.is_set():
                ok, frame = self.cap.retrieve()
                if ok:
                    self.latest = (frame, last_frame)
                    self.want.clear()
                    self.ready.set()

    def run(self):
        threading.Thread(target=self._reader, daemon=True).start()
        n, t = 0, time.monotonic()
        next_at = 0.0
        while True:
            # Rate limit: at ~27 fps / 270 % CPU the Pi overheated and froze. Ask for a frame only
            # when it is time, so no frame is decoded and then thrown away.
            wait = next_at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            next_at = time.monotonic() + 1.0 / MAX_FPS
            self.ready.clear()
            self.want.set()
            if not self.ready.wait(timeout=1.0):
                self.fps, self.tag = 0.0, None
                continue
            frame, stamp = self.latest
            frame = cv2.resize(frame, self.size)
            if self.rotate is not None:
                frame = cv2.rotate(frame, self.rotate)
            self.detect(frame, stamp)
            n += 1
            if time.monotonic() - t >= 1.0:
                self.fps, n, t = n / (time.monotonic() - t), 0, time.monotonic()
            cv2.putText(frame, f'{time.strftime("%H:%M:%S")}  {self.fps:4.1f} fps  detect {self.detect_ms:3.0f} ms',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                with self.cond:
                    self.jpeg = buf.tobytes()
                    self.cond.notify_all()


class Gimbal:
    def __init__(self, cam):
        self.cam = cam
        self.bus = gh.open_bus()
        self.positions = {1: None, 2: None, 3: None}
        self.log_lines = []
        self.mode = None        # None, 'homing', 'calibrating', 'tracking' or 'stabilizing'
        self.imu = None         # IMU A, opened at the first stabilisation (not used otherwise)
        self.imu_calibration = DEFAULT_CALIBRATION if os.path.exists(DEFAULT_CALIBRATION) else ''
        self.stop = threading.Event()
        self.lock = threading.Lock()
        threading.Thread(target=self._poll, daemon=True).start()

    @property
    def busy(self):
        return self.mode is not None

    def set_pos(self, node, pos):
        self.positions[node] = gh.joint_angle(pos)   # shown relative to the saved zero

    def start(self, mode, fn):
        """Run fn() in a thread as the one motor task; False if another task is running."""
        with self.lock:
            if self.mode is not None:
                return False
            self.mode = mode
        self.stop.clear()

        def run():
            try:
                fn()
            except gh.Abort as e:
                self.log(f'ABORT: {e}. Motors keep holding their last target.')
            except Exception as e:  # keep the server alive and show the error on the page
                self.log(f'ERROR: {e!r}')
            finally:
                self.mode = None
        threading.Thread(target=run, daemon=True).start()
        return True

    def start_calibrate(self):
        return self.start('calibrating', lambda: tag_track.calibrate(
            self.bus, self.cam, self.log, self.stop, on_pos=self.set_pos))

    def start_track(self, gain):
        return self.start('tracking', lambda: tag_track.track(
            self.bus, self.cam, self.log, self.stop, gain=gain, on_pos=self.set_pos))

    def start_stabilize(self, axes, limits, max_rate, hold_only=False, vision_gain=0.0):
        def fn():
            vision = None
            if vision_gain > 0 and not hold_only:
                J = tag_track.load_calibration()
                if J is None:
                    raise gh.Abort('image feedback needs the tracking calibration; press ① first')
                vision = imu_stab.VisionFeedback(self.cam, J, gain=vision_gain,
                                                 latency=tag_track.CAMERA_LATENCY)
            if self.imu is None:
                self.log(f'opening IMU A (calibration: {self.imu_calibration or "none"})')
                self.imu = ImuA(calibration=self.imu_calibration)
                time.sleep(0.5)
            here = os.path.dirname(os.path.abspath(__file__))
            stamp = time.strftime('%m%d_%H%M%S')
            csv_path = os.path.join(here, f'{"ref" if hold_only else "stab"}_{stamp}.csv')
            tag_path = os.path.join(here, f'tags_{stamp}.csv')   # AprilTag check (tag_check.py)
            self.cam.log_tags(tag_path)
            try:
                imu_stab.stabilize(self.bus, self.imu, self.log, self.stop, axes=axes, limits=limits,
                                   max_rate=max_rate, on_pos=self.set_pos, csv_path=csv_path,
                                   hold_only=hold_only, vision=vision)
            finally:
                self.cam.log_tags(None)
            self.log(f'tags logged to {tag_path}')
        return self.start('stabilizing', fn)

    def log(self, text):
        line = f'{time.strftime("%H:%M:%S")}  {text}'
        print(line, flush=True)
        self.log_lines = (self.log_lines + [line])[-200:]

    def _poll(self):
        # Paused while homing: a 'relative 0' read between ramp targets could disturb the move.
        while True:
            if not self.busy:
                for node in (1, 2, 3):
                    self.positions[node] = gh.joint_angle(gh.read(self.bus, node))
            time.sleep(0.3)

    def start_home(self, speed):
        def fn():
            self.log(f'homing at {speed:.0f} deg/s')
            results = [gh.home(self.bus, node, speed, log=self.log, stop=self.stop) for node in (2, 3, 1)]
            self.log('done: all at zero, motors holding.' if all(results) else 'done, but not all at zero.')
        return self.start('homing', fn)


def make_handler(cam, gimbal):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body, ctype='application/json'):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ('/', '/index.html'):
                self.reply(200, PAGE, 'text/html; charset=utf-8')
            elif self.path == '/api/status':
                self.reply(200, json.dumps({'positions': gimbal.positions, 'busy': gimbal.busy,
                                            'mode': gimbal.mode,
                                            'calibrated': os.path.exists(tag_track.CALIB_FILE),
                                            'tag': cam.tag, 'fps': round(cam.fps, 1),
                                            'detect_ms': round(cam.detect_ms, 1),
                                            'temp': cpu_temp(),
                                            'log': gimbal.log_lines[-50:]}).encode())
            elif self.path == '/stream.mjpg':
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                try:
                    while True:
                        with cam.cond:
                            cam.cond.wait(timeout=1.0)
                            jpeg = cam.jpeg
                        if jpeg is None:
                            continue
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                         + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == '/api/home':
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                    speed = float(body.get('speed', 30))
                except (ValueError, TypeError):
                    return self.reply(400, '速度格式錯誤'.encode(), 'text/plain; charset=utf-8')
                if not 1.0 <= speed <= 60.0:
                    return self.reply(400, '速度要在 1 到 60 °/s 之間'.encode(), 'text/plain; charset=utf-8')
                if not gimbal.start_home(speed):
                    return self.reply(409, f'忙碌中（{gimbal.mode}）'.encode(), 'text/plain; charset=utf-8')
                self.reply(200, b'{}')
            elif self.path == '/api/calibrate':
                if not gimbal.start_calibrate():
                    return self.reply(409, f'忙碌中（{gimbal.mode}）'.encode(), 'text/plain; charset=utf-8')
                self.reply(200, b'{}')
            elif self.path == '/api/track':
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                    gain = float(body.get('gain', 0.3))
                except (ValueError, TypeError):
                    return self.reply(400, '增益格式錯誤'.encode(), 'text/plain; charset=utf-8')
                if not 0.05 <= gain <= 0.8:
                    return self.reply(400, '增益要在 0.05 到 0.8 之間'.encode(), 'text/plain; charset=utf-8')
                if not gimbal.start_track(gain):
                    return self.reply(409, f'忙碌中（{gimbal.mode}）'.encode(), 'text/plain; charset=utf-8')
                self.reply(200, b'{}')
            elif self.path == '/api/stabilize':
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                    axes = [str(a) for a in body.get('axes', ['yaw'])]
                    limits = {str(k): float(v) for k, v in body.get('limits', {}).items()}
                    max_rate = float(body.get('max_rate', 60))
                    hold_only = bool(body.get('hold_only', False))
                    vision_gain = float(body.get('vision_gain', 0) or 0)
                except (ValueError, TypeError, AttributeError):
                    return self.reply(400, '格式錯誤'.encode(), 'text/plain; charset=utf-8')
                bad = [a for a in axes if a not in imu_stab.NAMES] +                       [k for k, v in limits.items() if k not in imu_stab.NAMES or not 5 <= v <= imu_stab.MAX_LIMITS[k]]
                if not axes or bad or not 5 <= max_rate <= 90:
                    return self.reply(400, f'參數錯誤：{bad or axes}（範圍 5 到 yaw 90 / pitch 45 / roll 30，速度 5 到 90）'.encode(),
                                      'text/plain; charset=utf-8')
                if vision_gain and not 0.05 <= vision_gain <= 0.8:
                    return self.reply(400, '影像增益要在 0.05 到 0.8 之間'.encode(), 'text/plain; charset=utf-8')
                if not gimbal.start_stabilize(axes, limits, max_rate, hold_only, vision_gain):
                    return self.reply(409, f'忙碌中（{gimbal.mode}）'.encode(), 'text/plain; charset=utf-8')
                self.reply(200, b'{}')
            elif self.path == '/api/stop':
                gimbal.stop.set()
                gimbal.log('stop requested')
                self.reply(200, b'{}')
            else:
                self.send_error(404)
    return Handler


def find_camera():
    """The USB camera by name, so a re-plug that renumbers /dev/videoN does not matter."""
    by_id = '/dev/v4l/by-id'
    if os.path.isdir(by_id):
        for name in sorted(os.listdir(by_id)):
            if 'DECXIN' in name and name.endswith('video-index0'):
                return os.path.realpath(os.path.join(by_id, name))
    return 0


def main():
    global MAX_FPS, DETECT_SCALE
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--rotate', type=int, default=0, choices=[0, 90, 180, 270])
    p.add_argument('--device', default=None, help='camera device, e.g. /dev/video1 (default: find by name)')
    p.add_argument('--fps', type=float, default=MAX_FPS, help='frames processed per second (default 15)')
    p.add_argument('--detect-scale', type=float, default=DETECT_SCALE,
                   help='image scale for the tag search (default 0.5; 1.0 finds smaller/farther tags)')
    a = p.parse_args()
    MAX_FPS = min(max(a.fps, 1.0), 30.0)
    DETECT_SCALE = min(max(a.detect_scale, 0.25), 1.0)
    device = a.device or find_camera()
    print(f'camera {device}', flush=True)
    cam = TagCamera(device, 960, 540, a.rotate)
    gimbal = Gimbal(cam)
    print(f'gimbal page on http://0.0.0.0:{a.port}/', flush=True)
    try:
        ThreadingHTTPServer(('0.0.0.0', a.port), make_handler(cam, gimbal)).serve_forever()
    finally:
        gimbal.bus.shutdown()


if __name__ == '__main__':
    main()
