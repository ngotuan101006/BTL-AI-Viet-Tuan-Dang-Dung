#!/usr/bin/env python3
"""
AIR DRAWING - Thu thap du lieu v3.6 (Net muot, pinch on dinh)
"""

import os

# RTSP qua TCP: tranh mat goi UDP gay loi giai ma. Phai dat truoc khi mo camera.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import argparse
import csv
import json
import math
import platform
import queue
import re
import shutil
import threading
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from urllib.parse import parse_qs, urlparse

import cv2
import mediapipe as mp
import numpy as np

cv2.setUseOptimized(True)


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


# ==========================================
# 1. CAU HINH
# ==========================================

SCRIPT_VERSION = "3.6-web"

WIDTH = 480
HEIGHT = 270

# Pinch ratio tinh theo PIXEL (da bu ti le 16:9) / kich thuoc ban tay
PINCH_RATIO_ON = 0.29     # nho hon -> chum (ha but). Kho chum: tang len 0.40
PINCH_RATIO_OFF = 0.46    # lon hon -> tha (nhac but). Hay bi dut net: tang len 0.65
PINCH_CONFIRM_ON = 2
PINCH_CONFIRM_OFF = 2

# Bo loc One Euro: di cham thi khu rung, di nhanh thi it tre
EURO_MIN_CUTOFF = 1.2     # giam -> muot hon khi ve cham (nhung tre hon)
EURO_BETA = 0.02          # tang -> bam tay nhanh hon khi ve nhanh
EURO_D_CUTOFF = 1.0

MAX_GAP_SEC = 0.25        # mat tay ngan hon muc nay thi van noi net
MAX_JUMP_PX = 90          # nhay xa hon: bo 1 frame nhieu, neu lap lai thi tach net
MIN_MOVE_PX = 1.5         # vung chet chong rung
MIN_PEN_DOWN_FRAMES = 5

# Vung tay XUAT HIEN hop le. Da bat duoc tay roi thi duoc di ra ngoai vung nay
ROI_X = (0.12, 0.88)
ROI_Y = (0.10, 0.95)
HAND_SIZE_PX = (25, 220)

BRUSH_SIZE = 5
DRAW_COLOR = (0, 255, 0)

# RTSP
RTSP_OPEN_TIMEOUT_MS = 5000
RTSP_READ_TIMEOUT_MS = 3000
MAX_READ_FAILURES = 3
MAX_RECONNECT_ATTEMPTS = 5
STALE_FRAME_SEC = 1.0

QUIT_CONFIRM_SEC = 3.0
FLASH_SEC = 2.5
WEB_PORT = int(os.environ.get("AIRDRAW_WEB_PORT", "5000"))
JPEG_QUALITY = int(os.environ.get("AIRDRAW_JPEG_QUALITY", "55"))
WEB_PUSH_INTERVAL = 0.065  # Gioi han ~15 FPS day len web cho muot

DATASET_ROOT = Path(
    os.environ.get("AIRDRAW_DATASET_ROOT", "~/projects/air_drawing/dataset_v3")
).expanduser()

VALID_PERSONS = ["P{:02d}".format(i) for i in range(1, 21)]
VALID_LABELS = ["D", "T", "Z", "B", "NONE"]


# ==========================================
# 2. WEB STREAM SERVER
# ==========================================

INDEX_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Air Drawing Collect</title>
<style>
  body { background:#121212; color:#eee; font-family:sans-serif; text-align:center; margin:15px; }
  img { border:2px solid #00e676; width:960px; max-width:95vw; height:auto; background:#000; }
  .btns { margin-top:12px; }
  button { padding:10px 18px; margin:4px; font-size:15px; font-weight:bold; cursor:pointer; border-radius:6px; border:none; }
  .s { background:#00c853; color:#000; }
  .c { background:#ffab00; color:#000; }
  .u { background:#29b6f6; color:#000; }
  .h { background:#b0bec5; color:#000; }
  .b { background:#ce93d8; color:#000; }
  .q { background:#ff5252; color:#fff; }
</style>
</head>
<body>
  <h3>AIR DRAWING COLLECT V3.6 (MJPEG STREAM)</h3>
  <img src="/stream" />
  <div class="btns">
    <button class="s" onclick="sendKey('s')">[S] Luu mau</button>
    <button class="c" onclick="sendKey('c')">[C] Huy mau</button>
    <button class="u" onclick="sendKey('u')">[U] Hoan tac</button>
    <button class="h" onclick="sendKey('h')">[H] An/Hien xuong</button>
    <button class="b" onclick="sendKey('b')">[B] Che do nen den</button>
    <button class="q" onclick="sendKey('q')">[Q] Thoat</button>
  </div>
  <p style="color:#aaa;font-size:13px;">Bam phim truc tiep tren ban phim: S, C, U, H, B, Q</p>
  <script>
    function sendKey(k) { fetch('/key?k=' + encodeURIComponent(k)); }
    document.addEventListener('keydown', function(e) {
      const k = e.key.toLowerCase();
      if (['s','c','u','h','b','q'].includes(k)) sendKey(k);
    });
  </script>
</body>
</html>
""".encode("utf-8")


class WebDisplay:
    def __init__(self, port=5000, jpeg_quality=55):
        self.port = port
        self.jpeg_quality = jpeg_quality
        self._last_push = 0.0
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self.key_queue = queue.Queue()
        self._server = None
        self._thread = None

    def update_frame(self, bgr_img):
        now = time.time()
        if now - self._last_push < WEB_PUSH_INTERVAL:
            return
        self._last_push = now

        ok, buf = cv2.imencode(
            ".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        )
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
                    self.send_header(
                        "Content-Type",
                        "multipart/x-mixed-replace; boundary=FRAME"
                    )
                    self.end_headers()
                    last_seq = -1
                    try:
                        while True:
                            with parent._cond:
                                parent._cond.wait_for(
                                    lambda: parent._seq != last_seq, timeout=1.0
                                )
                                if parent._jpeg is None or parent._seq == last_seq:
                                    continue
                                frame_bytes = parent._jpeg
                                last_seq = parent._seq
                            self.wfile.write(b"--FRAME\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(
                                "Content-Length: {}\r\n\r\n".format(
                                    len(frame_bytes)
                                ).encode()
                            )
                            self.wfile.write(frame_bytes)
                            self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_response(404)
                    self.end_headers()

        self._server = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True
        )
        self._thread.start()

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()


# ==========================================
# 3. TIEN ICH & CAMERA RTSP
# ==========================================

def put_text(img, text, pos, scale=0.45, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def ask_choice(prompt, valid, preset=None):
    if preset is not None:
        value = preset.strip().upper()
        if value in valid:
            return value
        print("Gia tri '{}' khong hop le. Chon: {}".format(preset, ", ".join(valid)))
    while True:
        try:
            value = input(prompt).strip().upper()
        except EOFError:
            raise SystemExit("Khong co dau vao. Dung --participant va --label.")
        if value in valid:
            return value
        print("Khong hop le. Chon: {}".format(", ".join(valid)))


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
                print("CAMERA: Ket noi lai thanh cong.")
                return True
            cap.release()
            print("CAMERA: Ket noi lai that bai ({}/{}).".format(attempt, MAX_RECONNECT_ATTEMPTS))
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
                    print("CANH BAO: Dang ket noi lai camera...")
                    if not self._reconnect():
                        if not self.stop_event.is_set():
                            self.failed = True
                            print("ERROR: Khong the ket noi lai camera.")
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
                self._cap = None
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


# ==========================================
# 4. LOGIC PINCH / LAM MUOT / LUU TRU
# ==========================================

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
            # dung chung 1 cutoff cho x va y de khong lam meo huong net
            cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
            a = self._alpha(cutoff, dt)
            self.x = a * p + (1 - a) * self.x
        return float(self.x[0]), float(self.x[1])


class StrokePainter:
    """Ve net cong muot: Bezier bac 2 di qua trung diem cac doan."""

    def __init__(self, canvas):
        self.canvas = canvas
        self.pts = []

    def _polyline(self, img, pts):
        arr = np.round(np.array(pts) * 16).astype(np.int32)  # sub-pixel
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


class SampleBuffer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.records = []
        self.started = False
        self.pen_down_frames = 0
        self.hand_frames = 0
        self.stroke_count = 0
        self.stroke_id = 0
        self.t_start = None

    @property
    def has_drawing(self):
        return self.pen_down_frames > 0


class SampleStore:
    _NUM = re.compile(r"^(?:\.deleted_)?sample_(\d+)$")
    _LIVE = re.compile(r"^sample_(\d+)$")

    def __init__(self, root, participant, label):
        self.participant = participant
        self.label = label
        self.label_dir = Path(root) / participant / label
        self.label_dir.mkdir(parents=True, exist_ok=True)
        numbers = []
        live = 0
        for entry in self.label_dir.iterdir():
            if not entry.is_dir():
                continue
            m = self._NUM.match(entry.name)
            if m:
                numbers.append(int(m.group(1)))
            if self._LIVE.match(entry.name):
                live += 1
        self.next_number = max(numbers) + 1 if numbers else 1
        self.total_count = live
        self.session_count = 0
        self.last_saved = None

    @property
    def next_name(self):
        return "sample_{:04d}".format(self.next_number)

    def save(self, buf, canvas, context):
        name = self.next_name
        final_dir = self.label_dir / name
        tmp_dir = self.label_dir / (".tmp_" + name)
        try:
            if tmp_dir.exists():
                shutil.rmtree(str(tmp_dir))
            if final_dir.exists():
                raise FileExistsError(str(final_dir))
            tmp_dir.mkdir()
            self._write_landmarks(tmp_dir / "landmarks.jsonl", buf.records)
            self._write_trajectory(tmp_dir / "trajectory.csv", buf.records)
            if not cv2.imwrite(str(tmp_dir / "drawing.png"), canvas):
                raise IOError("Khong ghi duoc drawing.png")
            metadata = self._build_metadata(name, buf, context)
            with open(str(tmp_dir / "metadata.json"), "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=4, ensure_ascii=False)
            tmp_dir.rename(final_dir)
        except Exception as exc:
            print("ERROR: Luu mau that bai: {}".format(exc))
            shutil.rmtree(str(tmp_dir), ignore_errors=True)
            return None
        self.last_saved = final_dir
        self.next_number += 1
        self.total_count += 1
        self.session_count += 1
        return final_dir, metadata

    def delete_last(self):
        if self.last_saved is None or not self.last_saved.exists():
            return None
        target = self.last_saved.with_name(".deleted_" + self.last_saved.name)
        self.last_saved.rename(target)
        name = self.last_saved.name
        self.last_saved = None
        self.total_count = max(0, self.total_count - 1)
        self.session_count = max(0, self.session_count - 1)
        return name

    @staticmethod
    def _write_landmarks(path, records):
        with open(str(path), "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")

    @staticmethod
    def _write_trajectory(path, records):
        def val(v):
            return "" if v is None else v
        with open(str(path), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "frame_id", "sample_frame_id", "timestamp_sec",
                "x", "y", "pinch_distance", "pen_down", "event",
                "stroke_id", "hand_detected",
                "sample_time_sec", "x_raw_norm", "y_raw_norm",
                "pinch_ratio", "pen_held",
            ])
            for r in records:
                tip = r["index_tip"]
                raw = r["index_tip_raw"]
                writer.writerow([
                    r["frame_id"], r["sample_frame_id"], r["timestamp_sec"],
                    tip["x"] if tip else "", tip["y"] if tip else "",
                    val(r["pinch_distance"]), int(r["pen_down"]), r["event"],
                    r["stroke_id"], int(r["hand_detected"]),
                    r["sample_time_sec"],
                    raw["x"] if raw else "", raw["y"] if raw else "",
                    val(r["pinch_ratio"]), int(r["pen_held"]),
                ])

    def _build_metadata(self, name, buf, ctx):
        recs = buf.records
        duration = recs[-1]["sample_time_sec"] - recs[0]["sample_time_sec"]
        pen_recs = [r for r in recs if r["pen_down"]]
        pen_pts = [r["index_tip"] for r in pen_recs if r["index_tip"]]
        bbox = None
        if pen_pts:
            xs = [p["x"] for p in pen_pts]
            ys = [p["y"] for p in pen_pts]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
        return {
            "script_version": SCRIPT_VERSION,
            "participant_id": self.participant,
            "label": self.label,
            "sample_id": name,
            "session_id": ctx["session_id"],
            "created_at": datetime.now().isoformat(),
            "frame_count": len(recs),
            "hand_detected_frames": buf.hand_frames,
            "pen_down_frames": buf.pen_down_frames,
            "stroke_count": buf.stroke_count,
            "duration_sec": round(duration, 4),
            "mean_fps": round((len(recs) - 1) / duration, 2) if duration > 0 else None,
            "first_pen_down_sample_frame": pen_recs[0]["sample_frame_id"],
            "last_pen_down_sample_frame": pen_recs[-1]["sample_frame_id"],
            "drawing_bbox_px": bbox,
            "resolution": [WIDTH, HEIGHT],
            "source_resolution": ctx["source_size"],
            "pinch_ratio_on": PINCH_RATIO_ON,
            "pinch_ratio_off": PINCH_RATIO_OFF,
            "pinch_confirm_on_frames": PINCH_CONFIRM_ON,
            "pinch_confirm_off_frames": PINCH_CONFIRM_OFF,
            "max_gap_sec": MAX_GAP_SEC,
            "pinch_ratio_detect": "pixel_distance / max(palm_width, 0.75 * palm_length)",
            "smoother": {"type": "one_euro", "min_cutoff": EURO_MIN_CUTOFF, "beta": EURO_BETA},
            "drawing_color_bgr": list(DRAW_COLOR),
            "brush_size": BRUSH_SIZE,
            "image_flipped_horizontally": True,
            "versions": {
                "python": platform.python_version(),
                "opencv": cv2.__version__,
                "mediapipe": getattr(mp, "__version__", "unknown"),
            },
            "files": ["landmarks.jsonl", "trajectory.csv", "drawing.png", "metadata.json"],
        }


# ==========================================
# 5. UNG DUNG THU THAP
# ==========================================

class Collector:
    def __init__(self, reader, hands, store, web):
        self.reader = reader
        self.hands = hands
        self.store = store
        self.web = web
        self.participant = store.participant
        self.label = store.label

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.session_id = uuid.uuid4().hex[:8]
        self.t0 = time.perf_counter()
        self.source_size = None

        self.canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.buf = SampleBuffer()
        self.pinch = PinchDetector()
        self.smoother = OneEuroFilter(EURO_MIN_CUTOFF, EURO_BETA, EURO_D_CUTOFF)
        self.painter = StrokePainter(self.canvas)

        self.pending = []       # (diem, chi so record) cho xac nhan tha tay
        self.last_raw = None
        self.last_hand_t = None
        self.outliers = 0
        self.cursor = None
        self.previous_pen_down = False
        self.frame_id = 0

        self.fps = 0.0
        self._fps_count = 0
        self._fps_start = time.time()

        self.last_seq = -1
        self.last_frame_time = None
        self.last_ratio = None

        self.flash_msg = ""
        self.flash_until = 0.0
        self.quit_armed_until = 0.0
        self.show_skeleton = True
        self.blackboard_mode = False
        self.cam_fps = 0.0
        self._fps_seq = 0

    def flash(self, msg, console=True):
        self.flash_msg = msg
        self.flash_until = time.time() + FLASH_SEC
        if console:
            print(msg)

    def end_stroke(self, add_tail=True):
        self.painter.finish(add_tail=add_tail)
        self.pending = []

    def reset_tracking(self):
        self.painter.pts = []
        self.pending = []
        self.smoother.reset()
        self.pinch.reset()
        self.previous_pen_down = False
        self.last_raw = None
        self.last_hand_t = None
        self.outliers = 0
        self.cursor = None

    def reset_sample(self):
        self.buf.reset()
        self.canvas[:] = 0
        self.reset_tracking()

    def process(self, raw_frame, t_capture):
        if self.source_size is None:
            h, w = raw_frame.shape[:2]
            self.source_size = [int(w), int(h)]

        frame = cv2.resize(raw_frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)

        timestamp_sec = t_capture - self.t0
        self.frame_id += 1

        pen_down = False
        pen_held = False
        pinch_distance = None
        pinch_ratio = None
        index_tip = None
        index_tip_raw = None
        landmarks_data = None
        handedness_data = None
        hand_detected = False

        # Mat tay qua lau -> ket thuc net va quen vi tri cu
        if self.last_hand_t is not None and timestamp_sec - self.last_hand_t > MAX_GAP_SEC:
            self.end_stroke()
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

        detect_ratio = None
        trimmed = False

        if hand is not None:
            self.missed_count = 0
            hand_detected = True
            self.last_hand_t = timestamp_sec
            lm = hand.landmark

            landmarks_data = [
                {"x": round(float(p.x), 6), "y": round(float(p.y), 6), "z": round(float(p.z), 6)}
                for p in lm
            ]
            if results.multi_handedness:
                c = results.multi_handedness[0].classification[0]
                handedness_data = {"label": c.label, "score": round(float(c.score), 4)}

            thumb, index = lm[4], lm[8]
            # Gia tri ghi vao dataset: giu cong thuc cu (toa do chuan hoa)
            pinch_distance = math.hypot(thumb.x - index.x, thumb.y - index.y)
            palm_width = math.hypot(lm[5].x - lm[17].x, lm[5].y - lm[17].y)
            if palm_width > 1e-6:
                pinch_ratio = pinch_distance / palm_width
            # Gia tri dung de nhan dien: theo pixel, on dinh khi xoay tay
            detect_ratio = px(4, 8) / hand_size

            index_tip_raw = {"x": round(float(index.x), 6), "y": round(float(index.y), 6)}

            was_active = self.pinch.active
            pen_down = self.pinch.update(detect_ratio)

            # Luon dung trung diem cai-tro: khong bi giat khi chum / tha
            raw = (min(WIDTH - 1.0, max(0.0, 0.5 * (thumb.x + index.x) * WIDTH)),
                   min(HEIGHT - 1.0, max(0.0, 0.5 * (thumb.y + index.y) * HEIGHT)))

            jumped = (self.last_raw is not None and
                      math.hypot(raw[0] - self.last_raw[0], raw[1] - self.last_raw[1]) > MAX_JUMP_PX)
            if jumped and self.outliers == 0:
                self.outliers = 1            # bo qua 1 frame nhieu
            else:
                if jumped:                   # tay that su da doi cho -> tach net
                    self.end_stroke()
                    self.smoother.reset()
                    self.previous_pen_down = False
                self.outliers = 0
                self.last_raw = raw
                self.cursor = self.smoother.update(raw[0], raw[1], timestamp_sec)

            if self.cursor is not None:
                index_tip = {"x": int(round(self.cursor[0])), "y": int(round(self.cursor[1]))}

            if pen_down:
                if self.pinch.off_count > 0:
                    # Ngon tay dang mo: chua ve, cho xac nhan
                    self.pending.append((self.cursor, len(self.buf.records)))
                elif not self.outliers:
                    for pt, _ in self.pending:
                        self.painter.add(pt)
                    self.pending = []
                    self.painter.add(self.cursor)
            elif was_active:
                # Da tha that: bo cac frame "duoi" de khong bi moc cuoi net
                tail = [i for _, i in self.pending if i < len(self.buf.records)]
                for n, i in enumerate(tail):
                    r = self.buf.records[i]
                    if r["pen_down"]:
                        self.buf.pen_down_frames -= 1
                    r["pen_down"] = False
                    r["pen_held"] = False
                    r["event"] = "pen_up" if n == 0 else ""
                trimmed = bool(tail)
                self.end_stroke(add_tail=False)

            if not self.blackboard_mode and self.show_skeleton:
                self.mp_draw.draw_landmarks(frame, hand, self.mp_hands.HAND_CONNECTIONS)

        else:
            self.pinch.reset_counts()
            self.missed_count = getattr(self, "missed_count", 0) + 1
            if self.pinch.active:
                if self.missed_count <= 3:
                    pen_down = True
                    pen_held = True
                else:
                    self.end_stroke(add_tail=False)
                    self.pinch.active = False

        event = ""
        if pen_down and not self.previous_pen_down:
            event = "pen_down"
            self.buf.stroke_id += 1
        elif self.previous_pen_down and not pen_down and not trimmed:
            event = "pen_up"
        self.previous_pen_down = pen_down

        if hand_detected:
            self.buf.started = True

        if self.buf.started:
            buf = self.buf
            if buf.t_start is None:
                buf.t_start = timestamp_sec
            if hand_detected:
                buf.hand_frames += 1
            if pen_down:
                buf.pen_down_frames += 1
            if event == "pen_down":
                buf.stroke_count += 1

            buf.records.append({
                "participant_id": self.participant,
                "label": self.label,
                "frame_id": self.frame_id,
                "sample_frame_id": len(buf.records) + 1,
                "timestamp_sec": round(timestamp_sec, 4),
                "sample_time_sec": round(timestamp_sec - buf.t_start, 4),
                "wall_time": datetime.now().isoformat(),
                "landmarks": landmarks_data,
                "index_tip": index_tip,
                "index_tip_raw": index_tip_raw,
                "pinch_distance": pinch_distance,
                "pinch_ratio": pinch_ratio,
                "pen_down": bool(pen_down),
                "pen_held": bool(pen_held),
                "event": event,
                "stroke_id": buf.stroke_id,
                "hand_detected": bool(hand_detected),
                "handedness": handedness_data,
            })

        self.last_ratio = detect_ratio
        return self._render(frame, pen_down, index_tip)

    def _tick_fps(self):
        self._fps_count += 1
        now = time.time()
        if now - self._fps_start >= 1.0:
            dt = now - self._fps_start
            self.fps = self._fps_count / dt
            self.cam_fps = (self.last_seq - self._fps_seq) / dt
            self._fps_seq = self.last_seq
            self._fps_count = 0
            self._fps_start = now

    def _render(self, frame, pen_down, index_tip):
        ink = self.canvas.copy()
        self.painter.draw_tail(ink)   # hien ca doan cuoi cho do tre
        if self.blackboard_mode:
            out = ink
        else:
            out = cv2.addWeighted(frame, 1.0, ink, 0.8, 0)
        # Con tro chi ve len anh hien thi, KHONG ve vao canvas
        if index_tip:
            cv2.circle(out, (index_tip["x"], index_tip["y"]), 5, (0, 255, 255),
                       -1 if pen_down else 1, cv2.LINE_AA)
        self._tick_fps()

        # Ve khung ROI mo de nguoi dung biet vung giơ tay hop le
        x1, y1 = int(WIDTH * ROI_X[0]), int(HEIGHT * ROI_Y[0])
        x2, y2 = int(WIDTH * ROI_X[1]), int(HEIGHT * ROI_Y[1])
        cv2.rectangle(out, (x1, y1), (x2, y2), (90, 90, 90), 1)

        # Thu nho chu va gop sat mep tren de khong che vung ve
        put_text(out, "{} [{}] | {}".format(
            self.participant, self.label, "DOWN" if pen_down else "UP"),
            (8, 14), 0.36, (0, 255, 0) if pen_down else (0, 0, 255))

        ratio_txt = ("R:{:.2f}".format(self.last_ratio) if self.last_ratio is not None else "R:N/A")
        put_text(out, "Save:{} (+{}) Next:{} | {}".format(
            self.store.total_count, self.store.session_count, self.store.next_name[-4:], ratio_txt),
            (8, 28), 0.33, (220, 220, 220))

        put_text(out, "FPS:{:.0f}/{:.0f}".format(self.fps, self.cam_fps), (WIDTH - 75, 14), 0.33)
        if self.buf.started:
            put_text(out, "REC {}f/{}s".format(
                len(self.buf.records), self.buf.stroke_count), (WIDTH - 85, 28), 0.33, (80, 80, 255))

        if time.time() < self.flash_until:
            put_text(out, self.flash_msg[:65], (8, HEIGHT - 20), 0.35, (0, 255, 255))

        put_text(out, "S:SAVE C:CANCEL U:UNDO H:HAND B:BLACK Q:QUIT", (8, HEIGHT - 7), 0.30, (180, 180, 180))
        return out

    def _status_screen(self, lines, color):
        screen = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        y = 85
        for text, scale, col in lines:
            put_text(screen, text, (35, y), scale, col or color, 1)
            y += 50
        return screen

    def save_sample(self):
        buf = self.buf
        if not buf.records:
            self.flash("Chua co du lieu de luu!")
            return
        if buf.pen_down_frames < MIN_PEN_DOWN_FRAMES:
            self.flash("Mau qua ngan ({} frame ve). Khong luu.".format(buf.pen_down_frames))
            return
        self.end_stroke()
        result = self.store.save(buf, self.canvas, {
            "session_id": self.session_id,
            "source_size": self.source_size,
        })
        if result is None:
            self.flash("LUU THAT BAI - thu lai (S).")
            return
        path, meta = result
        print("\nDA LUU MAU: {} | {} net | {:.2f}s".format(path.name, meta["stroke_count"], meta["duration_sec"]))
        self.flash("Da luu {} ({} net)".format(path.name, meta["stroke_count"]), console=False)
        self.reset_sample()

    def cancel_sample(self):
        self.reset_sample()
        self.flash("Da huy mau dang ve.")

    def undo_last(self):
        name = self.store.delete_last()
        if name is None:
            self.flash("Khong co mau nao de hoan tac.")
        else:
            self.flash("Da xoa {} (giu o .deleted_{})".format(name, name))

    def handle_key(self, key):
        if key == 255 or key == -1:
            return False
        ch = chr(key).lower() if 0 <= key < 128 else ""
        if ch == "s":
            self.save_sample()
        elif ch == "c":
            self.cancel_sample()
        elif ch == "u":
            self.undo_last()
        elif ch == "h":
            self.show_skeleton = not self.show_skeleton
        elif ch == "b":
            self.blackboard_mode = not self.blackboard_mode
            self.flash("Che do nen den: " + ("BAT" if self.blackboard_mode else "TAT"))
        elif ch == "q":
            now = time.time()
            if self.buf.has_drawing and now > self.quit_armed_until:
                self.quit_armed_until = now + QUIT_CONFIRM_SEC
                self.flash("Mau chua luu! Bam Q lan nua de thoat")
                return False
            return True
        return False

    def run(self):
        print("\n========== WEB STREAM SAN SANG ==========")
        print("Mo trinh duyet tren Windows truy cap: http://<IP_JETSON>:{}".format(self.web.port))
        print("Phim tat tren web: S (Luu) | C (Huy) | U (Undo) | H (Xuong tay) | B (Nen den) | Q (Thoat)")
        print("=========================================\n")

        while True:
            packet = self.reader.wait_frame(self.last_seq, timeout=0.05)

            if packet is not None:
                raw, self.last_seq, t_capture = packet
                self.last_frame_time = time.time()
                out_img = self.process(raw, t_capture)
                self.web.update_frame(out_img)

            elif self.reader.failed:
                self.web.update_frame(self._status_screen([("CAMERA DISCONNECTED", 0.7, (0, 0, 255))], (0, 0, 255)))
                time.sleep(1.5)
                print("ERROR: Camera mat ket noi!")
                return

            elif self.last_frame_time is None or time.time() - self.last_frame_time > STALE_FRAME_SEC:
                self.web.update_frame(self._status_screen([
                    ("AIR DRAWING WEB V3.6", 0.65, (0, 255, 0)),
                    ("WAITING FOR CAMERA...", 0.6, (255, 255, 255)),
                ], (255, 255, 255)))

            if self.handle_key(self.web.get_key()):
                print("\nThoat chuong trinh.")
                return


# ==========================================
# 6. MAIN
# ==========================================

def parse_args():
    ap = argparse.ArgumentParser(description="Thu thap du lieu Air Drawing (Web)")
    ap.add_argument("-p", "--participant", help="P01..P20")
    ap.add_argument("-l", "--label", help="D / T / Z / B / NONE")
    ap.add_argument("--rtsp", help="RTSP URL")
    ap.add_argument("--root", default=str(DATASET_ROOT), help="thu muc dataset")
    ap.add_argument("--port", type=int, default=WEB_PORT, help="Cong HTTP (mac dinh 5000)")
    return ap.parse_args()


def main():
    args = parse_args()

    print("\n========== AIR DRAWING V{} ==========".format(SCRIPT_VERSION))
    participant = ask_choice("Nhap ma nguoi tham gia (P01-P20): ", VALID_PERSONS, args.participant)
    label = ask_choice("Nhap nhan (D/T/Z/B/NONE): ", VALID_LABELS, args.label)

    store = SampleStore(Path(args.root).expanduser(), participant, label)
    print("Thu muc:", store.label_dir, "| Mau da co:", store.total_count)

    url = (args.rtsp or os.environ.get("AIRDRAW_RTSP") or input("\nNhap RTSP URL: ")).strip()
    if not url:
        raise SystemExit("ERROR: Chua co RTSP URL.")

    reader = RTSPReader(url)
    if not reader.connect():
        raise SystemExit("ERROR: Khong mo duoc camera RTSP!")

    hands = mp.solutions.hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.50,
    )

    web = WebDisplay(port=args.port, jpeg_quality=JPEG_QUALITY)
    web.start()
    reader.start()

    app = Collector(reader, hands, store, web)
    try:
        app.run()
    except KeyboardInterrupt:
        print("\nNgat boi nguoi dung (Ctrl+C).")
    finally:
        reader.stop()
        hands.close()
        web.stop()
        print("\nAIR DRAWING STOPPED | Mau luu phien nay:", store.session_count)


if __name__ == "__main__":
    main()