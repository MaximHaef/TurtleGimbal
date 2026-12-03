#!/usr/bin/env python3
"""Live MJPEG stream of the gimbal camera for viewing in a browser.

    python3 cam_stream.py [--port 8080] [--rotate 0|90|180|270] [--width 960 --height 540]

Open http://user-desktop.local:8080 in a browser on the same network. No password:
anyone on the network who knows the address can watch. Stop with Ctrl-C or
`pkill -f cam_stream.py`.
"""
import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

ROT = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>Gimbal camera</title>
<style>body{margin:0;background:#111;color:#ddd;font-family:sans-serif;text-align:center}
img{max-width:100vw;max-height:92vh}</style></head>
<body><img src="/stream.mjpg"><div>gimbal camera (user-desktop)</div></body></html>"""


class Camera:
    def __init__(self, device, width, height, rotate):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.size = (width, height)
        self.rotate = ROT[rotate]
        self.jpeg = None
        self.cond = threading.Condition()
        self.fps = 0.0
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        n, t = 0, time.monotonic()
        while True:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            frame = cv2.resize(frame, self.size)
            if self.rotate is not None:
                frame = cv2.rotate(frame, self.rotate)
            n += 1
            if time.monotonic() - t >= 1.0:
                self.fps, n, t = n / (time.monotonic() - t), 0, time.monotonic()
            cv2.putText(frame, f'{time.strftime("%H:%M:%S")}  {self.fps:4.1f} fps', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                with self.cond:
                    self.jpeg = buf.tobytes()
                    self.cond.notify_all()


def make_handler(cam):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path in ('/', '/index.html'):
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.end_headers()
                self.wfile.write(PAGE)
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
            elif self.path == '/snapshot.jpg':
                with cam.cond:
                    jpeg = cam.jpeg
                self.send_response(200 if jpeg else 503)
                self.send_header('Content-Type', 'image/jpeg')
                self.end_headers()
                if jpeg:
                    self.wfile.write(jpeg)
            else:
                self.send_error(404)
    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--rotate', type=int, default=0, choices=sorted(ROT))
    p.add_argument('--width', type=int, default=960)
    p.add_argument('--height', type=int, default=540)
    a = p.parse_args()
    cam = Camera(a.device, a.width, a.height, a.rotate)
    print(f'streaming on http://0.0.0.0:{a.port}/  (rotate {a.rotate})', flush=True)
    ThreadingHTTPServer(('0.0.0.0', a.port), make_handler(cam)).serve_forever()


if __name__ == '__main__':
    main()
