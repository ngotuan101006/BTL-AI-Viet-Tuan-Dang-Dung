#!/usr/bin/env python3
"""
AIR DRAWING - Thu thap du lieu v3.2

Ve tren khong bang dong tac "pinch" (ngon cai cham ngon tro), ghi lai
landmark / quy dao / anh ve cho tung mau.

Phim tat trong cua so:
    S : luu mau hien tai
    C : huy mau hien tai
    U : xoa mau vua luu gan nhat (chuyen vao thu muc an .deleted_*)
    Q : thoat (neu con mau chua luu: bam Q hai lan)

Cach chay:
    python collect_airdraw.py                       # hoi tung thong tin
    python collect_airdraw.py -p P01 -l D           # bo qua phan hoi
    AIRDRAW_RTSP="rtsp://..." python collect_airdraw.py -p P01 -l D

Bien moi truong:
    AIRDRAW_RTSP            RTSP URL (tranh go mat khau vao terminal)
    AIRDRAW_DATASET_ROOT    thu muc goc cua dataset
    AIRDRAW_GUI_DISPLAY / AIRDRAW_GUI_XAUTHORITY(_SET)  khoi phuc X11 forwarding

Cau truc dau ra (giu tuong thich v3.1, chi THEM truong/cot moi o cuoi):
    <root>/<Pxx>/<LABEL>/sample_0001/
        landmarks.jsonl   moi dong = 1 frame
        trajectory.csv    quy dao ngon tro + trang thai but
        drawing.png       anh net ve
        metadata.json     cau hinh + thong ke mau
"""

import argparse
import csv
import json
import math
import os
import platform
import re
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

cv2.setUseOptimized(True)

# ==========================================
# 1. CAU HINH
# ==========================================

SCRIPT_VERSION = "3.3"

WIDTH = 480
HEIGHT = 270

# Pinch: dung ti le (khoang cach ngon cai-tro / be rong long ban tay)
PINCH_RATIO_ON = 0.50
PINCH_RATIO_OFF = 0.75
PINCH_CONFIRM_ON = 3
PINCH_CONFIRM_OFF = 2

SMOOTH_ALPHA = 0.65
# MediaPipe Hands: 0 = lite (nhanh nhat, hop Jetson), 1 = full (chinh xac hon)
MODEL_COMPLEXITY = int(os.environ.get("AIRDRAW_MODEL_COMPLEXITY", "0"))

MAX_MISSED_HOLD = 5       # so frame mat tay van giu but dang ha
MIN_PEN_DOWN_FRAMES = 5   # it hon so nay thi coi la bam nham, khong cho luu

BRUSH_SIZE = 5
DRAW_COLOR = (0, 255, 0)

# RTSP
RTSP_OPEN_TIMEOUT_MS = 5000
RTSP_READ_TIMEOUT_MS = 3000
MAX_READ_FAILURES = 3
MAX_RECONNECT_ATTEMPTS = 5
STALE_FRAME_SEC = 1.0     # qua lau khong co frame moi -> hien man hinh cho

QUIT_CONFIRM_SEC = 3.0
FLASH_SEC = 2.5

DATASET_ROOT = Path(
    os.environ.get("AIRDRAW_DATASET_ROOT", "~/projects/air_drawing/dataset_v3")
).expanduser()

VALID_PERSONS = ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]
VALID_LABELS = ["D", "T", "Z", "B", "NONE"]

WINDOW_NAME = "AIR DRAWING COLLECT V3"


# ==========================================
# 2. TIEN ICH
# ==========================================

def put_text(img, text, pos, scale=0.45, color=(255, 255, 255), thick=1):
    """Chu co vien den de doc duoc tren moi nen."""
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)


def ask_choice(prompt, valid, preset=None):
    """Hoi cho den khi nhap hop le. preset (neu hop le) bo qua cau hoi."""
    if preset is not None:
        value = preset.strip().upper()
        if value in valid:
            return value
        print("Gia tri '{}' khong hop le. Chon: {}".format(
            preset, ", ".join(valid)))
    while True:
        try:
            value = input(prompt).strip().upper()
        except EOFError:
            raise SystemExit("Khong co dau vao. Dung --participant va --label.")
        if value in valid:
            return value
        print("Khong hop le. Chon: {}".format(", ".join(valid)))


def restore_gui_env():
    """MediaPipe khoi tao voi GDM/EGL; khoi phuc X11 Forwarding cho OpenCV."""
    gui_display = os.environ.get("AIRDRAW_GUI_DISPLAY")
    if gui_display:
        os.environ["DISPLAY"] = gui_display

    flag = os.environ.get("AIRDRAW_GUI_XAUTHORITY_SET")
    if flag == "1":
        gui_xauthority = os.environ.get("AIRDRAW_GUI_XAUTHORITY")
        if gui_xauthority:
            os.environ["XAUTHORITY"] = gui_xauthority
    elif flag == "0":
        os.environ.pop("XAUTHORITY", None)
    # Khong dat bien: giu nguyen XAUTHORITY do run_airdraw1.sh thiet lap (HDMI local)

    print("GUI DISPLAY:", os.environ.get("DISPLAY"))
    print("GUI XAUTHORITY:", os.environ.get("XAUTHORITY", "(mac dinh)"))


# ==========================================
# 3. CAMERA RTSP (THREAD RIENG)
# ==========================================

class RTSPReader(threading.Thread):
    """Doc frame lien tuc o thread nen, tu ket noi lai khi mat tin hieu.

    Moi frame kem thoi diem doc (perf_counter) de timestamp chinh xac hon
    thoi diem xu ly.
    """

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
        """Mo ket noi ban dau (goi truoc start())."""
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
            print("CAMERA: Ket noi lai that bai ({}/{}).".format(
                attempt, MAX_RECONNECT_ATTEMPTS))
        return False

    def run(self):
        failures = 0
        try:
            while not self.stop_event.is_set():
                ok, frame = self._cap.read()

                if not ok or frame is None:
                    failures += 1
                    if failures == 1:
                        print("CANH BAO: Camera doc frame that bai.")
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
                    self._frame = frame      # cap.read() tra mang moi moi lan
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
        """Cho frame moi hon last_seq. Tra (frame, seq, t) hoac None."""
        with self._cond:
            self._cond.wait_for(
                lambda: (self._seq != last_seq
                         or self.failed
                         or self.stop_event.is_set()),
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
# 4. LOGIC PINCH / LAM MUOT
# ==========================================

class PinchDetector:
    """Phat hien pinch co hysteresis va xac nhan nhieu frame."""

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


class EMASmoother:
    def __init__(self, alpha):
        self.alpha = alpha
        self.x = None
        self.y = None

    def update(self, x, y):
        if self.x is None:
            self.x, self.y = float(x), float(y)
        else:
            a = self.alpha
            self.x = a * x + (1 - a) * self.x
            self.y = a * y + (1 - a) * self.y
        return int(self.x), int(self.y)

    def reset(self):
        self.x = None
        self.y = None


# ==========================================
# 5. BO DEM MAU + LUU TRU
# ==========================================

class SampleBuffer:
    """Du lieu cua mot mau dang thu (co the nhieu net)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.records = []
        self.started = False
        self.pen_down_frames = 0
        self.hand_frames = 0
        self.stroke_count = 0
        self.stroke_id = 0
        self.t_start = None   # timestamp_sec cua frame dau tien trong mau

    @property
    def has_drawing(self):
        return self.pen_down_frames > 0


class SampleStore:
    """Quan ly thu muc <root>/<participant>/<label>/ va ghi mau an toan."""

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
                numbers.append(int(m.group(1)))  # ke ca mau da xoa: khong tai su dung so
            if self._LIVE.match(entry.name):
                live += 1

        self.next_number = max(numbers) + 1 if numbers else 1
        self.total_count = live       # tong mau hien co tren dia
        self.session_count = 0
        self.last_saved = None

    @property
    def next_name(self):
        return "sample_{:04d}".format(self.next_number)

    # ---- ghi mau (nguyen tu: ghi vao thu muc tam roi doi ten) ----

    def save(self, buf, canvas, context):
        name = self.next_name
        final_dir = self.label_dir / name
        tmp_dir = self.label_dir / (".tmp_" + name)

        try:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            if final_dir.exists():
                raise FileExistsError(str(final_dir))
            tmp_dir.mkdir()

            self._write_landmarks(tmp_dir / "landmarks.jsonl", buf.records)
            self._write_trajectory(tmp_dir / "trajectory.csv", buf.records)

            if not cv2.imwrite(str(tmp_dir / "drawing.png"), canvas):
                raise IOError("Khong ghi duoc drawing.png")

            metadata = self._build_metadata(name, buf, context)
            with open(tmp_dir / "metadata.json", "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=4, ensure_ascii=False)

            tmp_dir.rename(final_dir)
        except Exception as exc:  # noqa: BLE001
            print("ERROR: Luu mau that bai: {}".format(exc))
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return None

        self.last_saved = final_dir
        self.next_number += 1
        self.total_count += 1
        self.session_count += 1
        return final_dir, metadata

    def delete_last(self):
        """Chuyen mau luu gan nhat vao thu muc an (co the khoi phuc thu cong)."""
        if self.last_saved is None or not self.last_saved.exists():
            return None
        target = self.last_saved.with_name(".deleted_" + self.last_saved.name)
        self.last_saved.rename(target)
        name = self.last_saved.name
        self.last_saved = None
        self.total_count = max(0, self.total_count - 1)
        self.session_count = max(0, self.session_count - 1)
        return name

    # ---- chi tiet ghi file ----

    @staticmethod
    def _write_landmarks(path, records):
        with open(path, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")

    @staticmethod
    def _write_trajectory(path, records):
        def val(v):
            return "" if v is None else v

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "frame_id", "sample_frame_id", "timestamp_sec",
                "x", "y", "pinch_distance", "pen_down", "event",
                "stroke_id", "hand_detected",
                # cot moi (them o cuoi de khong pha loader cu)
                "sample_time_sec", "x_raw_norm", "y_raw_norm",
                "pinch_ratio", "pen_held",
            ])
            for r in records:
                tip = r["index_tip"]
                raw = r["index_tip_raw"]
                writer.writerow([
                    r["frame_id"],
                    r["sample_frame_id"],
                    r["timestamp_sec"],
                    tip["x"] if tip else "",
                    tip["y"] if tip else "",
                    val(r["pinch_distance"]),
                    int(r["pen_down"]),
                    r["event"],
                    r["stroke_id"],
                    int(r["hand_detected"]),
                    r["sample_time_sec"],
                    raw["x"] if raw else "",
                    raw["y"] if raw else "",
                    val(r["pinch_ratio"]),
                    int(r["pen_held"]),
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
            "max_missed_hold_frames": MAX_MISSED_HOLD,
            "smooth_alpha": SMOOTH_ALPHA,
            "drawing_color_bgr": list(DRAW_COLOR),
            "brush_size": BRUSH_SIZE,
            "image_flipped_horizontally": True,
            "versions": {
                "python": platform.python_version(),
                "opencv": cv2.__version__,
                "mediapipe": getattr(mp, "__version__", "unknown"),
            },
            "files": [
                "landmarks.jsonl", "trajectory.csv",
                "drawing.png", "metadata.json",
            ],
        }


# ==========================================
# 6. UNG DUNG THU THAP
# ==========================================

class Collector:
    def __init__(self, reader, hands, store):
        self.reader = reader
        self.hands = hands
        self.store = store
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
        self.smoother = EMASmoother(SMOOTH_ALPHA)

        self.prev_pt = None
        self.missed_frames = 0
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
        self.cam_fps = 0.0
        self._fps_seq = 0

    # ---------- thong bao tren man hinh ----------

    def flash(self, msg, console=True):
        self.flash_msg = msg
        self.flash_until = time.time() + FLASH_SEC
        if console:
            print(msg)

    # ---------- trang thai ----------

    def reset_tracking(self):
        self.prev_pt = None
        self.smoother.reset()
        self.pinch.reset()
        self.previous_pen_down = False
        self.missed_frames = 0

    def reset_sample(self):
        self.buf.reset()
        self.canvas[:] = 0
        self.reset_tracking()

    # ---------- xu ly 1 frame ----------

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

        if results.multi_hand_landmarks:
            hand_detected = True
            self.missed_frames = 0
            hand = results.multi_hand_landmarks[0]
            lm = hand.landmark

            landmarks_data = [
                {"x": round(float(p.x), 6),
                 "y": round(float(p.y), 6),
                 "z": round(float(p.z), 6)}
                for p in lm
            ]

            if results.multi_handedness:
                c = results.multi_handedness[0].classification[0]
                handedness_data = {"label": c.label, "score": round(float(c.score), 4)}

            thumb, index = lm[4], lm[8]
            pinch_distance = math.hypot(thumb.x - index.x, thumb.y - index.y)
            palm_width = math.hypot(lm[5].x - lm[17].x, lm[5].y - lm[17].y)
            if palm_width > 1e-6:
                pinch_ratio = pinch_distance / palm_width

            index_tip_raw = {"x": round(float(index.x), 6),
                             "y": round(float(index.y), 6)}

            x = min(WIDTH - 1, max(0, int(index.x * WIDTH)))
            y = min(HEIGHT - 1, max(0, int(index.y * HEIGHT)))
            x, y = self.smoother.update(x, y)
            index_tip = {"x": x, "y": y}

            pen_down = self.pinch.update(pinch_ratio)

            if pen_down:
                if self.prev_pt is not None:
                    cv2.line(self.canvas, self.prev_pt, (x, y),
                             DRAW_COLOR, BRUSH_SIZE, cv2.LINE_AA)
                else:
                    cv2.circle(self.canvas, (x, y),
                               max(1, BRUSH_SIZE // 2), DRAW_COLOR, -1)
                self.prev_pt = (x, y)
            else:
                self.prev_pt = None

            if self.show_skeleton:
                self.mp_draw.draw_landmarks(frame, hand, self.mp_hands.HAND_CONNECTIONS)
            cv2.circle(frame, (x, y), 7, DRAW_COLOR, -1)

        else:
            self.pinch.reset_counts()
            self.missed_frames += 1

            if self.missed_frames <= MAX_MISSED_HOLD:
                # Mat tay ngan: giu trang thai but, danh dau de de loc sau nay
                if self.pinch.active:
                    pen_down = True
                    pen_held = True
            else:
                self.prev_pt = None
                self.smoother.reset()
                self.pinch.active = False

        self.last_ratio = pinch_ratio

        # ---- su kien but ----
        event = ""
        if pen_down and not self.previous_pen_down:
            event = "pen_down"
            self.buf.stroke_id += 1
        elif self.previous_pen_down and not pen_down:
            event = "pen_up"
        self.previous_pen_down = pen_down

        # ---- ghi du lieu (bat dau khi lan dau thay tay) ----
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
                "timestamp_sec": round(timestamp_sec, 4),       # tu luc chay chuong trinh
                "sample_time_sec": round(timestamp_sec - buf.t_start, 4),  # tu dau mau
                "wall_time": datetime.now().isoformat(),
                "landmarks": landmarks_data,
                "index_tip": index_tip,                         # pixel 480x270, da lam muot
                "index_tip_raw": index_tip_raw,                 # chuan hoa 0-1, chua lam muot
                "pinch_distance": pinch_distance,
                "pinch_ratio": pinch_ratio,
                "pen_down": bool(pen_down),
                "pen_held": bool(pen_held),                     # True = but giu do mat tay
                "event": event,
                "stroke_id": buf.stroke_id,
                "hand_detected": bool(hand_detected),
                "handedness": handedness_data,
            })

        return self._render(frame, pen_down)

    # ---------- hien thi ----------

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

    def _render(self, frame, pen_down):
        out = cv2.addWeighted(frame, 1.0, self.canvas, 0.8, 0)
        self._tick_fps()

        put_text(out, "{} - {}".format(self.participant, self.label),
                 (10, 22), 0.55)
        put_text(out, "PEN DOWN" if pen_down else "PEN UP", (10, 45), 0.5,
                 (0, 255, 0) if pen_down else (0, 0, 255))
        put_text(out, "Saved: {} (session {}) | Next: {}".format(
            self.store.total_count, self.store.session_count,
            self.store.next_name[-4:]), (10, 68))

        ratio_txt = ("Pinch ratio: {:.3f}".format(self.last_ratio)
                     if self.last_ratio is not None else "Pinch ratio: N/A")
        put_text(out, ratio_txt, (10, 91), 0.48, (255, 255, 0))
        put_text(out, "ON: {} | OFF: {}".format(
            self.pinch.on_count, self.pinch.off_count),
            (10, 114), 0.45, (255, 255, 0))

        put_text(out, "FPS: {:.1f} (cam {:.1f})".format(self.fps, self.cam_fps),
                 (WIDTH - 175, 22))
        if self.buf.started:
            put_text(out, "REC {}f / {} stroke".format(
                len(self.buf.records), self.buf.stroke_count),
                (WIDTH - 175, 68), 0.45, (80, 80, 255))

        if time.time() < self.flash_until:
            put_text(out, self.flash_msg[:58], (10, HEIGHT - 32),
                     0.45, (0, 255, 255))

        put_text(out, "S: SAVE  C: CANCEL  U: UNDO  H: HAND  Q: QUIT",
                 (10, HEIGHT - 10), 0.4)
        return out

    def _status_screen(self, lines, color):
        screen = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        y = 85
        for text, scale, col in lines:
            put_text(screen, text, (35, y), scale, col or color, 1)
            y += 50
        return screen

    # ---------- phim ----------

    def save_sample(self):
        buf = self.buf
        if not buf.records:
            self.flash("Chua co du lieu de luu!")
            return
        if buf.pen_down_frames < MIN_PEN_DOWN_FRAMES:
            self.flash("Mau qua ngan ({} frame ve). Khong luu.".format(
                buf.pen_down_frames))
            return

        result = self.store.save(buf, self.canvas, {
            "session_id": self.session_id,
            "source_size": self.source_size,
        })
        if result is None:
            self.flash("LUU THAT BAI - mau van con trong bo nho, thu lai (S).")
            return

        path, meta = result
        print("\nDA LUU MAU:", path.name)
        print("Nhan:", self.label)
        print("So frame:", meta["frame_count"])
        print("So frame co tay:", meta["hand_detected_frames"])
        print("So frame pen down:", meta["pen_down_frames"])
        print("So net:", meta["stroke_count"])
        print("Thoi luong: {:.2f}s".format(meta["duration_sec"]))
        print("Thu muc:", path)
        self.flash("Da luu {} ({} net)".format(path.name, meta["stroke_count"]),
                   console=False)
        self.reset_sample()
        print("San sang thu mau tiep theo.")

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
        """Tra True neu can thoat."""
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
        elif ch == "q":
            now = time.time()
            if self.buf.has_drawing and now > self.quit_armed_until:
                self.quit_armed_until = now + QUIT_CONFIRM_SEC
                self.flash("Mau chua luu! Q lan nua: thoat | S: luu")
                return False
            return True
        return False

    # ---------- vong lap chinh ----------

    def run(self):
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, WIDTH * 2, HEIGHT * 2)

        print("\n========== HUONG DAN ==========")
        print("Nguoi / nhan:", self.participant, self.label)
        print("Pinch de ve, tha pinch de nhac but")
        print("S: Luu | C: Huy | U: Xoa mau vua luu | H: An/hien khung tay | Q: Thoat")
        print("Mot mau co the gom nhieu net.")
        print("================================")

        while True:
            packet = self.reader.wait_frame(self.last_seq, timeout=0.05)

            if packet is not None:
                raw, self.last_seq, t_capture = packet
                self.last_frame_time = time.time()
                cv2.imshow(WINDOW_NAME, self.process(raw, t_capture))

            elif self.reader.failed:
                cv2.imshow(WINDOW_NAME, self._status_screen(
                    [("CAMERA DISCONNECTED", 0.7, (0, 0, 255))], (0, 0, 255)))
                cv2.waitKey(1500)
                print("ERROR: Camera mat ket noi!")
                if self.buf.has_drawing:
                    print("Canh bao: mau dang ve chua duoc luu.")
                return

            elif (self.last_frame_time is None
                  or time.time() - self.last_frame_time > STALE_FRAME_SEC):
                # Chi hien man hinh cho khi that su lau khong co frame
                cv2.imshow(WINDOW_NAME, self._status_screen([
                    ("AIR DRAWING COLLECT V3", 0.65, (0, 255, 0)),
                    ("WAITING FOR CAMERA...", 0.6, (255, 255, 255)),
                    ("Press Q to quit", 0.5, (180, 180, 180)),
                ], (255, 255, 255)))

            key = cv2.waitKey(1) & 0xFF
            if self.handle_key(key):
                print("\nThoat chuong trinh.")
                return


# ==========================================
# 7. MAIN
# ==========================================

def parse_args():
    ap = argparse.ArgumentParser(description="Thu thap du lieu Air Drawing")
    ap.add_argument("-p", "--participant", help="P01..P08")
    ap.add_argument("-l", "--label", help="D / T / Z / B / NONE")
    ap.add_argument("--rtsp", help="RTSP URL (hoac bien moi truong AIRDRAW_RTSP)")
    ap.add_argument("--root", default=str(DATASET_ROOT), help="thu muc dataset")
    return ap.parse_args()


def main():
    args = parse_args()

    print("\n========== AIR DRAWING V{} ==========".format(SCRIPT_VERSION))
    print("Nguoi tham gia:", ", ".join(VALID_PERSONS))
    participant = ask_choice("Nhap ma nguoi tham gia (P01-P08): ",
                             VALID_PERSONS, args.participant)
    print("Nhan can thu thap:", ", ".join(VALID_LABELS))
    label = ask_choice("Nhap nhan (D/T/Z/B/NONE): ", VALID_LABELS, args.label)

    store = SampleStore(Path(args.root).expanduser(), participant, label)
    print("\nNguoi tham gia:", participant)
    print("Nhan:", label)
    print("Thu muc:", store.label_dir)
    print("Mau da co: {} | Mau tiep theo: {}".format(
        store.total_count, store.next_name))

    url = args.rtsp or os.environ.get("AIRDRAW_RTSP") or input("\nNhap RTSP URL: ")
    url = url.strip()
    if not url:
        raise SystemExit("ERROR: Chua co RTSP URL.")

    reader = RTSPReader(url)
    print("CAMERA: Dang mo ket noi RTSP...")
    if not reader.connect():
        raise SystemExit("ERROR: Khong mo duoc camera RTSP!")
    print("CAMERA: Da mo ket noi RTSP.")

    if not hasattr(mp, "solutions"):
        reader.stop()
        raise SystemExit(
            "ERROR: Ban mediapipe nay khong con mp.solutions. "
            "Hay cai ban co ho tro (vd: pip install 'mediapipe<0.10.30')."
        )

    try:
        hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            model_complexity=MODEL_COMPLEXITY,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    except TypeError:  # mediapipe cu khong co model_complexity
        hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    print("MEDIAPIPE: model_complexity =", MODEL_COMPLEXITY)
    restore_gui_env()

    reader.start()
    app = Collector(reader, hands, store)

    try:
        app.run()
    except KeyboardInterrupt:
        print("\nNgat boi nguoi dung (Ctrl+C).")
        if app.buf.has_drawing:
            print("Canh bao: mau dang ve chua duoc luu.")
    finally:
        reader.stop()
        hands.close()
        cv2.destroyAllWindows()
        print("\nAIR DRAWING V{} STOPPED".format(SCRIPT_VERSION))
        print("Nguoi tham gia:", participant)
        print("Nhan:", label)
        print("Mau luu trong phien nay:", store.session_count)
        print("Tong mau hien co:", store.total_count)
        print("Du lieu tai:", store.label_dir)


if __name__ == "__main__":
    main()