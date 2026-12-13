#!/usr/bin/env python3
"""
AIR DRAWING RECOGNIZER v5.1 - Dong bo 100% voi collect_airdraw_web.py v3.6
"""

import os
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import json
import math
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from urllib.parse import parse_qs, urlparse

import cv2
import mediapipe as mp
import numpy as np
from recognizer_v5 import AirLetterRecognizer, CLASSES

cv2.setUseOptimized(True)


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


# ==========================================
# 1. CAU HINH DONG BO 100% VOI COLLECT V3.6
# ==========================================
WIDTH = 480
HEIGHT = 270

PINCH_RATIO_ON = 0.29
PINCH_RATIO_OFF = 0.56
PINCH_CONFIRM_ON = 2
PINCH_CONFIRM_OFF = 3

EURO_MIN_CUTOFF = 1.2
EURO_BETA = 0.02
EURO_D_CUTOFF = 1.0

MAX_GAP_SEC = 0.25
MAX_JUMP_PX = 90
MIN_MOVE_PX = 1.5
MIN_PEN_DOWN_FRAMES = 5
AUTO_PREDICT_DELAY = 999.0  # Giay cho sau khi nha tay de chot chu

ROI_X = (0.12, 0.88)
ROI_Y = (0.10, 0.95)
HAND_SIZE_PX = (25, 220)

BRUSH_SIZE = 5
DRAW_COLOR = (0, 255, 0)

RTSP_OPEN_TIMEOUT_MS = 5000
RTSP_READ_TIMEOUT_MS = 3000
MAX_READ_FAILURES = 3
MAX_RECONNECT_ATTEMPTS = 5
STALE_FRAME_SEC = 1.0

WEB_PORT = int(os.environ.get("AIRDRAW_WEB_PORT", "5000"))
JPEG_QUALITY = int(os.environ.get("AIRDRAW_JPEG_QUALITY", "65"))
WEB_PUSH_INTERVAL = 0.055


# ==========================================
# 2. GIAO DIEN WEB STREAM + KET QUA REALTIME
# ==========================================
INDEX_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Air Drawing Recognizer v5</title>
<style>
  body { background:#111827; color:#f3f4f6; font-family:sans-serif; margin:16px; }
  .wrap { max-width:1100px; margin:auto; display:grid; grid-template-columns:1.5fr 1fr; gap:18px; }
  .card { background:#1f2937; border-radius:12px; padding:16px; box-shadow:0 4px 15px rgba(0,0,0,0.4); }
  img { border:2px solid #00e676; width:100%; height:auto; border-radius:8px; background:#000; }
  .big-char { font-size:96px; font-weight:bold; text-align:center; color:#00e676; line-height:1.05; margin:8px 0; }
  .sub { text-align:center; color:#9ca3af; font-size:14px; margin-bottom:14px; }
  .bar-row { display:flex; align-items:center; margin:7px 0; font-size:14px; }
  .bar-lbl { width:55px; font-weight:bold; }
  .bar-bg { flex:1; background:#374151; height:14px; border-radius:7px; overflow:hidden; margin:0 10px; }
  .bar-fill { height:100%; background:#3b82f6; transition:width 0.12s; }
  .history { background:#111827; padding:10px 14px; border-radius:8px; font-size:26px; letter-spacing:6px; min-height:36px; margin-top:8px; color:#fbbf24; font-weight:bold; }
  .btns { display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }
  button { flex:1; min-width:105px; padding:10px; font-size:14px; font-weight:bold; cursor:pointer; border-radius:6px; border:none; }
  .p { background:#00c853; color:#000; }
  .c { background:#ffab00; color:#000; }
  .x { background:#607d8b; color:#fff; }
  .h { background:#b0bec5; color:#000; }
  .b { background:#ce93d8; color:#000; }
  .q { background:#ff5252; color:#fff; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h3 style="margin-top:0;color:#00e676;">AIR DRAWING RECOGNIZER V5 (LIVE STREAM)</h3>
    <img src="/stream" />
    <div class="btns">
      <button class="p" onclick="sendKey('p')">[P] Nhan dien ngay</button>
      <button class="c" onclick="sendKey('c')">[C] Xoa net</button>
      <button class="x" onclick="sendKey('x')">[X] Xoa chuoi</button>
      <button class="h" onclick="sendKey('h')">[H] Xuong tay</button>
      <button class="b" onclick="sendKey('b')">[B] Nen den</button>
      <button class="q" onclick="sendKey('q')">[Q] Thoat</button>
    </div>
    <p style="color:#9ca3af;font-size:13px;margin-bottom:0;">
      Chum ngon cai + ngon tro de viet -> Tha tay ra 0.55s he thong tu dong nhan dien chu (D, T, Z, B).
    </p>
  </div>
  <div class="card">
    <h3 style="margin-top:0;text-align:center;">KET QUA NHAN DIEN</h3>
    <div id="char" class="big-char">-</div>
    <div id="meta" class="sub">Do tin cay: 0% | Tre: 0 ms</div>
    <div id="bars"></div>
    <div style="margin-top:16px;font-size:13px;color:#9ca3af;">Chuoi ky tu da nhan dien:</div>
    <div id="hist" class="history"></div>
  </div>
</div>
<script>
  const classes = ["D", "T", "Z", "B", "NONE"];
  const barsDiv = document.getElementById("bars");
  classes.forEach(c => {
    barsDiv.innerHTML += `<div class="bar-row"><div class="bar-lbl">${c}</div><div class="bar-bg"><div id="b_${c}" class="bar-fill" style="width:0%"></div></div><div id="p_${c}" style="width:48px;text-align:right">0%</div></div>`;
  });
  function sendKey(k) { fetch('/key?k=' + encodeURIComponent(k)); }
  document.addEventListener('keydown', function(e) {
    const k = e.key.toLowerCase();
    if (['p',' ','c','x','h','b','q'].includes(k)) sendKey(k);
  });
  setInterval(async () => {
    try {
      const r = await fetch('/status');
      const d = await r.json();
      document.getElementById('char').innerText = d.char;
      document.getElementById('meta').innerText = `Do tin cay: ${d.conf}% | Inference: ${d.latency_ms} ms`;
      document.getElementById('hist').innerText = d.history.join('');
      classes.forEach(c => {
        const v = d.probs[c] || 0;
        document.getElementById('b_' + c).style.width = v + '%';
        document.getElementById('p_' + c).innerText = v + '%';
      });
    } catch(e) {}
  }, 200);
</script>
</body>
</html>
""".encode("utf-8")


class WebDisplay:
    def __init__(self, port=5000, jpeg_quality=65):
        self.port = port
        self.jpeg_quality = jpeg_quality
        self._last_push = 0.0
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self.key_queue = queue.Queue()
        self.status_lock = threading.Lock()
        self.status_data = {
            "char": "-",
            "conf": 0.0,
            "probs": {c: 0.0 for c in CLASSES},
            "latency_ms": 0.0,
            "history": [],
        }
        self._server = None
        self._thread = None

    def update_status(self, char, conf, probs, latency_ms):
        with self.status_lock:
            self.status_data["char"] = char
            self.status_data["conf"] = round(conf * 100.0, 1)
            self.status_data["probs"] = {k: round(v * 100.0, 1) for k, v in probs.items()}
            self.status_data["latency_ms"] = round(latency_ms, 1)
            if char != "NONE":
                self.status_data["history"].append(char)
                if len(self.status_data["history"]) > 24:
                    self.status_data["history"].pop(0)

    def clear_history(self):
        with self.status_lock:
            self.status_data["history"].clear()
            self.status_data["char"] = "-"
            self.status_data["conf"] = 0.0

    def update_frame(self, bgr_img):
        now = time.time()
        if now - self._last_push < WEB_PUSH_INTERVAL:
            return
        self._last_push = now
        ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            with self._cond:
                self._jpeg = buf.tobytes()
                self._seq += 1
                self._cond.notify_all()

    def get_key(self):
        try:
            return self.key_queue.get_nowait()
        except queue.Empty:
            return -1

    def start(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(INDEX_HTML)))
                    self.end_headers()
                    self.wfile.write(INDEX_HTML)
                elif parsed.path == "/status":
                    with parent.status_lock:
                        payload = json.dumps(parent.status_data).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(payload)
                elif parsed.path == "/key":
                    qs = parse_qs(parsed.query)
                    k = qs.get("k", [""])[0]
                    if k:
                        parent.key_queue.put(ord(k[0]))
                    self.send_response(204)
                    self.end_headers()
                elif parsed.path == "/stream":
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                    self.end_headers()
                    last_seq = -1
                    try:
                        while True:
                            with parent._cond:
                                parent._cond.wait_for(lambda: parent._seq != last_seq, timeout=1.0)
                                if parent._jpeg is None or parent._seq == last_seq:
                                    continue
                                frame_bytes = parent._jpeg
                                last_seq = parent._seq
                            self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write("Content-Length: {}\r\n\r\n".format(len(frame_bytes)).encode())
                            self.wfile.write(frame_bytes + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_response(404)
                    self.end_headers()

        self._server = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()


# ==========================================
# 3. CAMERA RTSP & BO LOC MUOT (GIONG V3.6)
# ==========================================
def put_text(img, text, pos, scale=0.45, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class RTSPReader(threading.Thread):
    def __init__(self, url):
        super().__init__(daemon=True, name="rtsp-reader")
        self.url = url
        self.stop_event = threading.Event()
        self.failed = False
        self._cap = None
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._t = 0.0

    def _open(self):
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, RTSP_OPEN_TIMEOUT_MS,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, RTSP_READ_TIMEOUT_MS,
        ]
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, params)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def connect(self):
        cap = self._open()
        if not cap.isOpened():
            cap.release()
            return False
        self._cap = cap
        return True

    def _reconnect(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        for attempt in range(1, MAX_RECONNECT_ATTEMPTS + 1):
            if self.stop_event.wait(1.0):
                return False
            cap = self._open()
            if cap.isOpened():
                self._cap = cap
                return True
            cap.release()
        return False

    def run(self):
        failures = 0
        try:
            while not self.stop_event.is_set():
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures < MAX_READ_FAILURES:
                        time.sleep(0.05)
                        continue
                    if not self._reconnect():
                        if not self.stop_event.is_set():
                            self.failed = True
                        break
                    failures = 0
                    continue
                failures = 0
                t = time.perf_counter()
                with self._cond:
                    self._frame = frame
                    self._seq += 1
                    self._t = t
                    self._cond.notify_all()
        finally:
            if self._cap is not None:
                self._cap.release()
            with self._cond:
                self._cond.notify_all()

    def wait_frame(self, last_seq, timeout):
        with self._cond:
            self._cond.wait_for(
                lambda: (self._seq != last_seq or self.failed or self.stop_event.is_set()),
                timeout,
            )
            if self._seq == last_seq or self._frame is None:
                return None
            return self._frame, self._seq, self._t

    def stop(self):
        self.stop_event.set()
        if self.is_alive():
            self.join(timeout=RTSP_READ_TIMEOUT_MS / 1000.0 + 2.0)


class PinchDetector:
    def __init__(self):
        self.active = False
        self.on_count = 0
        self.off_count = 0

    def update(self, ratio):
        if ratio is None:
            self.reset_counts()
            return self.active
        if not self.active:
            self.off_count = 0
            self.on_count = self.on_count + 1 if ratio < PINCH_RATIO_ON else 0
            if self.on_count >= PINCH_CONFIRM_ON:
                self.active = True
                self.on_count = 0
        else:
            self.on_count = 0
            self.off_count = self.off_count + 1 if ratio > PINCH_RATIO_OFF else 0
            if self.off_count >= PINCH_CONFIRM_OFF:
                self.active = False
                self.off_count = 0
        return self.active

    def reset_counts(self):
        self.on_count = 0
        self.off_count = 0

    def reset(self):
        self.active = False
        self.reset_counts()


class OneEuroFilter:
    def __init__(self, min_cutoff, beta, d_cutoff):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self.x = None
        self.dx = np.zeros(2)
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))

    def update(self, x, y, t):
        p = np.array([x, y], dtype=float)
        if self.x is None:
            self.x, self.t = p, t
        else:
            dt = max(t - self.t, 1e-3)
            self.t = t
            a_d = self._alpha(self.d_cutoff, dt)
            self.dx = a_d * (p - self.x) / dt + (1 - a_d) * self.dx
            cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
            a = self._alpha(cutoff, dt)
            self.x = a * p + (1 - a) * self.x
        return float(self.x[0]), float(self.x[1])


class StrokePainter:
    def __init__(self, canvas):
        self.canvas = canvas
        self.pts = []

    def _polyline(self, img, pts):
        arr = np.round(np.array(pts) * 16).astype(np.int32)
        cv2.polylines(img, [arr], False, DRAW_COLOR, BRUSH_SIZE, cv2.LINE_AA, 4)

    def add(self, pt):
        p = np.array(pt, dtype=float)
        if not self.pts:
            self.pts = [p]
            cv2.circle(self.canvas, (int(round(p[0])), int(round(p[1]))),
                       BRUSH_SIZE // 2, DRAW_COLOR, -1, cv2.LINE_AA)
            return
        if np.linalg.norm(p - self.pts[-1]) < MIN_MOVE_PX:
            return
        self.pts.append(p)
        if len(self.pts) == 2:
            self._polyline(self.canvas, [self.pts[0], (self.pts[0] + p) / 2])
            return
        p0, p1, p2 = self.pts[-3:]
        a, b = (p0 + p1) / 2, (p1 + p2) / 2
        self._polyline(self.canvas, [
            (1 - t) ** 2 * a + 2 * (1 - t) * t * p1 + t ** 2 * b
            for t in np.linspace(0, 1, 12)
        ])

    def draw_tail(self, img):
        if len(self.pts) >= 2:
            self._polyline(img, [(self.pts[-2] + self.pts[-1]) / 2, self.pts[-1]])

    def finish(self, add_tail=True):
        if add_tail:
            self.draw_tail(self.canvas)
        self.pts = []


# ==========================================
# 4. UNG DUNG NHAN DIEN THOI GIAN THUC
# ==========================================
class LiveRecognizerApp:
    def __init__(self, reader, hands, recognizer, web):
        self.reader = reader
        self.hands = hands
        self.recognizer = recognizer
        self.web = web

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.t0 = time.perf_counter()
        self.canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.pinch = PinchDetector()
        self.smoother = OneEuroFilter(EURO_MIN_CUTOFF, EURO_BETA, EURO_D_CUTOFF)
        self.painter = StrokePainter(self.canvas)

        self.norm_points = []      # Toa do [0..1] da loc muot de dua vao ONNX
        self.pending = []
        self.last_raw = None
        self.last_hand_t = None
        self.last_pen_up_t = None
        self.pending_predict = False
        self.outliers = 0
        self.cursor = None
        self.previous_pen_down = False
        self.missed_count = 0

        self.last_pred_char = "-"
        self.last_pred_conf = 0.0
        self.fps = 0.0
        self._fps_count = 0
        self._fps_start = time.time()
        self.last_seq = -1
        self.last_frame_time = None
        self.show_skeleton = True
        self.blackboard_mode = False

    def clear_drawing(self):
        self.canvas[:] = 0
        self.norm_points.clear()
        self.painter.pts = []
        self.pending = []
        self.smoother.reset()
        self.pinch.reset()
        self.previous_pen_down = False
        self.pending_predict = False
        self.last_raw = None
        self.cursor = None

    def run_prediction(self):
        self.pending_predict = False
        if len(self.norm_points) < MIN_PEN_DOWN_FRAMES:
            self.clear_drawing()
            return
        t_start = time.time()
        char, conf, probs = self.recognizer.predict(self.norm_points)
        dt_ms = (time.time() - t_start) * 1000.0
        self.last_pred_char = char
        self.last_pred_conf = conf * 100.0
        self.web.update_status(char, conf, probs, dt_ms)
        print("NHAN DIEN: {} ({:.1f}%) | {:.1f} ms | {}".format(char, conf * 100.0, dt_ms, {k: round(v*100,1) for k,v in probs.items()}))
        self.clear_drawing()

    def process(self, raw_frame, t_capture):
        frame = cv2.resize(raw_frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)

        timestamp_sec = t_capture - self.t0
        pen_down = False
        index_tip = None

        if self.last_hand_t is not None and timestamp_sec - self.last_hand_t > MAX_GAP_SEC:
            self.painter.finish()
            self.pinch.reset()
            self.smoother.reset()
            self.last_raw = None
            self.last_hand_t = None
            self.cursor = None

        hand = None
        if results.multi_hand_landmarks:
            candidate = results.multi_hand_landmarks[0]
            lm = candidate.landmark

            def px(a, b):
                return math.hypot((lm[a].x - lm[b].x) * WIDTH, (lm[a].y - lm[b].y) * HEIGHT)

            hand_size = max(px(5, 17), 0.75 * px(0, 9))
            in_roi = (ROI_X[0] < lm[0].x < ROI_X[1]) and (ROI_Y[0] < lm[0].y < ROI_Y[1])
            tracking = self.last_hand_t is not None
            if HAND_SIZE_PX[0] < hand_size < HAND_SIZE_PX[1] and (tracking or in_roi):
                hand = candidate

        if hand is not None:
            self.missed_count = 0
            self.last_hand_t = timestamp_sec
            lm = hand.landmark
            thumb, index = lm[4], lm[8]

            def px(a, b):
                return math.hypot((lm[a].x - lm[b].x) * WIDTH, (lm[a].y - lm[b].y) * HEIGHT)

            hand_size = max(px(5, 17), 0.75 * px(0, 9))
            detect_ratio = px(4, 8) / hand_size

            was_active = self.pinch.active
            pen_down = self.pinch.update(detect_ratio)

            raw = (
                min(WIDTH - 1.0, max(0.0, 0.5 * (thumb.x + index.x) * WIDTH)),
                min(HEIGHT - 1.0, max(0.0, 0.5 * (thumb.y + index.y) * HEIGHT)),
            )

            jumped = (self.last_raw is not None and
                      math.hypot(raw[0] - self.last_raw[0], raw[1] - self.last_raw[1]) > MAX_JUMP_PX)
            if jumped and self.outliers == 0:
                self.outliers = 1
            else:
                if jumped:
                    self.painter.finish()
                    self.smoother.reset()
                    self.previous_pen_down = False
                self.outliers = 0
                self.last_raw = raw
                self.cursor = self.smoother.update(raw[0], raw[1], timestamp_sec)

            if self.cursor is not None:
                index_tip = {"x": int(round(self.cursor[0])), "y": int(round(self.cursor[1]))}

            if pen_down:
                self.pending_predict = False
                if self.pinch.off_count > 0:
                    self.pending.append((self.cursor, len(self.norm_points)))
                elif not self.outliers and self.cursor is not None:
                    for pt, _ in self.pending:
                        self.painter.add(pt)
                        self.norm_points.append((pt[0], pt[1]))
                    self.pending = []
                    self.painter.add(self.cursor)
                    self.norm_points.append((self.cursor[0], self.cursor[1]))
            elif was_active:
                if self.pending:
                    cut_idx = self.pending[0][1]
                    del self.norm_points[cut_idx:]
                self.painter.finish(add_tail=False)
                self.pending = []
                if len(self.norm_points) >= MIN_PEN_DOWN_FRAMES:
                    self.last_pen_up_t = timestamp_sec
                    self.pending_predict = True

            if not self.blackboard_mode and self.show_skeleton:
                self.mp_draw.draw_landmarks(frame, hand, self.mp_hands.HAND_CONNECTIONS)
        else:
            self.pinch.reset_counts()
            self.missed_count += 1
            if self.pinch.active:
                if self.missed_count <= 3:
                    pen_down = True
                else:
                    self.painter.finish(add_tail=False)
                    self.pinch.active = False
                    if len(self.norm_points) >= MIN_PEN_DOWN_FRAMES:
                        self.last_pen_up_t = timestamp_sec
                        self.pending_predict = True

        self.previous_pen_down = pen_down

        # Tu dong nhan dien sau khi nha tay AUTO_PREDICT_DELAY giay
        if self.pending_predict and not pen_down and self.last_pen_up_t is not None:
            if (timestamp_sec - self.last_pen_up_t) >= AUTO_PREDICT_DELAY:
                self.run_prediction()

        return self._render(frame, pen_down, index_tip)

    def _render(self, frame, pen_down, index_tip):
        ink = self.canvas.copy()
        self.painter.draw_tail(ink)
        out = ink if self.blackboard_mode else cv2.addWeighted(frame, 1.0, ink, 0.85, 0)

        if index_tip:
            cv2.circle(out, (index_tip["x"], index_tip["y"]), 5, (0, 255, 255),
                       -1 if pen_down else 1, cv2.LINE_AA)

        self._fps_count += 1
        now = time.time()
        if now - self._fps_start >= 1.0:
            self.fps = self._fps_count / (now - self._fps_start)
            self._fps_count = 0
            self._fps_start = now

        x1, y1 = int(WIDTH * ROI_X[0]), int(HEIGHT * ROI_Y[0])
        x2, y2 = int(WIDTH * ROI_X[1]), int(HEIGHT * ROI_Y[1])
        cv2.rectangle(out, (x1, y1), (x2, y2), (90, 90, 90), 1)

        put_text(out, "RECOGNIZER V5 | {}".format("DANG VE" if pen_down else "SAN SANG"),
                 (8, 16), 0.42, (0, 255, 0) if pen_down else (220, 220, 220))
        put_text(out, "FPS:{:.0f}".format(self.fps), (WIDTH - 65, 16), 0.38)
        if self.last_pred_char != "-":
            put_text(out, "KQ: {} ({:.0f}%)".format(self.last_pred_char, self.last_pred_conf),
                     (WIDTH - 140, 36), 0.52, (0, 255, 255), 2)
        return out

    def handle_key(self, key):
        if key in (-1, 255):
            return False
        ch = chr(key).lower() if 0 <= key < 128 else ""
        if ch in ("p", " "):
            self.run_prediction()
        elif ch == "c":
            self.clear_drawing()
        elif ch == "x":
            self.web.clear_history()
            self.last_pred_char = "-"
        elif ch == "h":
            self.show_skeleton = not self.show_skeleton
        elif ch == "b":
            self.blackboard_mode = not self.blackboard_mode
        elif ch == "q":
            return True
        return False

    def run(self):
        print("\n========== AIR DRAWING RECOGNIZER V5 SAN SANG ==========")
        print("Mo trinh duyet Windows truy cap: http://192.168.1.45:{}".format(self.web.port))
        print("========================================================\n")
        while True:
            packet = self.reader.wait_frame(self.last_seq, timeout=0.05)
            if packet is not None:
                raw, self.last_seq, t_capture = packet
                self.last_frame_time = time.time()
                out_img = self.process(raw, t_capture)
                self.web.update_frame(out_img)
            elif self.reader.failed:
                print("ERROR: Camera mat ket noi!")
                return
            if self.handle_key(self.web.get_key()):
                return


def main():
    url = os.environ.get("AIRDRAW_RTSP", "rtsp://admin:NWKGIC@192.168.1.198:554/h264/ch1/sub/av_stream").strip()
    reader = RTSPReader(url)
    if not reader.connect():
        raise SystemExit("ERROR: Khong mo duoc camera RTSP!")

    hands = mp.solutions.hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.50,
    )
    recognizer = AirLetterRecognizer("airletters_hybrid_v5_4d.onnx", conf_thresh=0.45)

    web = WebDisplay(port=WEB_PORT, jpeg_quality=JPEG_QUALITY)
    web.start()
    reader.start()

    app = LiveRecognizerApp(reader, hands, recognizer, web)
    try:
        app.run()
    except KeyboardInterrupt:
        print("\nNgat boi nguoi dung.")
    finally:
        reader.stop()
        hands.close()
        web.stop()


if __name__ == "__main__":
    main()
