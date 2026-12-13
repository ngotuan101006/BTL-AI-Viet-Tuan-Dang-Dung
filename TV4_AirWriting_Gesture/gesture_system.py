"""Nhieu nguoi - nhieu tay: gan tay vao khuon mat, chi nguoi duoc cap quyen moi ra lenh."""
import threading
import time
from collections import deque

import numpy as np

from command_map import LETTER_CODES
from multi_pen import (
    _chaikin_smooth,
    WIDTH, HEIGHT, PenSession, hand_metrics
)

MAX_DX = 3.0            # lech ngang toi da (theo be rong mat)
DY_RANGE = (-1.5, 4.0)  # tay nam tu ngang cam tro xuong (theo chieu cao mat)
RATIO_RANGE = (0.2, 1.4)  # hand_size / be rong mat (cung do sau)
RATIO_TYPICAL = 0.55


def box_to_hand_space(box, frame_w, frame_h):
    """Bbox khung goc -> khong gian tay (resize 480x270 + lat guong)."""
    x1, y1, x2, y2 = [float(v) for v in box]
    sx, sy = WIDTH / float(frame_w), HEIGHT / float(frame_h)
    return ((frame_w - x2) * sx, y1 * sy, (frame_w - x1) * sx, y2 * sy)


def assign_hands_to_tracks(hands, boxes_hs, prev_wrists=None):
    """hands: list dict {wrist:(x,y)px, size:px}. boxes_hs: {track_id: box trong khong gian tay}.
    Tra ve {track_id: hand_index}; moi mat toi da 1 tay, moi tay thuoc toi da 1 mat."""
    prev_wrists = prev_wrists or {}
    cands = []
    for i, h in enumerate(hands):
        wx, wy = h["wrist"]
        for tid, (x1, y1, x2, y2) in boxes_hs.items():
            fw, fh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
            dx = abs(wx - 0.5 * (x1 + x2)) / fw
            dy = (wy - y2) / fh
            ratio = h["size"] / fw
            if dx > MAX_DX or not (DY_RANGE[0] <= dy <= DY_RANGE[1]):
                continue
            if not (RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1]):
                continue
            cost = dx + 0.3 * abs(dy - 1.5) + 0.5 * abs(ratio - RATIO_TYPICAL)
            pw = prev_wrists.get(tid)
            if pw is not None:   # dinh tay cu: tranh doi tay giua chung
                cost += 0.5 * np.hypot(wx - pw[0], wy - pw[1]) / fw
            cands.append((cost, i, tid))

    cands.sort(key=lambda c: c[0])
    used_h, used_t, out = set(), set(), {}
    for cost, i, tid in cands:
        if i in used_h or tid in used_t:
            continue
        used_h.add(i)
        used_t.add(tid)
        out[tid] = i
    return out


class CommandDispatcher(object):
    """Nhan net ve hoan tat -> nhan chu -> kiem tra quyen LAI -> gui ra sink."""

    def __init__(self, recognizer, auth, sink, global_cooldown=1.5, history=30):
        self.recognizer = recognizer
        self.auth = auth
        self.sink = sink
        self.global_cooldown = global_cooldown
        self.events = deque(maxlen=history)
        self._lock = threading.Lock()
        self._last_send = -1e9

    def on_stroke(self, track_id, points):
        t0 = time.time()
        letter, conf, probs = self.recognizer.predict(points)
        ms = (time.time() - t0) * 1000.0
        name = self.auth.name_of(track_id)
        ev = {"time": time.time(), "track_id": track_id, "name": name,
              "letter": letter, "conf": conf, "ms": ms, "sent": False,
              "reason": ""}

        if letter not in LETTER_CODES:
            ev["reason"] = "NONE"
        elif not self.auth.is_authorized(track_id):      # kiem tra lai luc gui
            ev["reason"] = "NOT_AUTHORIZED"
        else:
            with self._lock:
                now = time.monotonic()
                if now - self._last_send < self.global_cooldown:
                    ev["reason"] = "COOLDOWN"
                else:
                    ok = self.sink.send(letter, LETTER_CODES[letter], track_id, name)
                    ev["sent"] = bool(ok)
                    ev["reason"] = "OK" if ok else "SINK_FAIL"
                    if ok:
                        self._last_send = now

        self.events.append(ev)
        print("[GESTURE] track={} name={} letter={} conf={:.2f} -> {}".format(
            track_id, name, letter, conf, ev["reason"]), flush=True)
        return ev


def make_mediapipe_detector(max_hands=2):
    import os
    import sys
    import struct
    import pickle
    import subprocess

    here = os.path.dirname(os.path.abspath(__file__))
    srv_script = os.path.join(here, "hand_server.py")
    air_py = "/home/tuan/projects/air_drawing/.venv/bin/python3"
    py_bin = air_py if os.path.exists(air_py) else sys.executable

    proc = subprocess.Popen(
        [py_bin, srv_script, str(max_hands)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    ready = proc.stdout.readline()
    if ready.strip() != b"OK":
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        raise RuntimeError("hand_server init failed: " + err)

    def detect(frame_hs_bgr):
        h, w = frame_hs_bgr.shape[:2]
        proc.stdin.write(struct.pack("<II", h, w))
        proc.stdin.write(frame_hs_bgr.tobytes())
        proc.stdin.flush()
        sz_buf = proc.stdout.read(4)
        if not sz_buf or len(sz_buf) < 4:
            return []
        (sz,) = struct.unpack("<I", sz_buf)
        data = bytearray()
        while len(data) < sz:
            chunk = proc.stdout.read(sz - len(data))
            if not chunk:
                break
            data.extend(chunk)
        return pickle.loads(bytes(data)) if len(data) == sz else []

    def close():
        try:
            proc.stdin.close()
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:
            pass

    detect.close = close
    return detect


class GestureWorker(threading.Thread):
    """Chay tay + gan tay + ve chu trong luong rieng, khong keo cham vong lap khuon mat."""

    def __init__(self, auth, dispatcher, detector=None, max_hands=4):
        super(GestureWorker, self).__init__(name="GestureWorker", daemon=True)
        self.auth = auth
        self.dispatcher = dispatcher
        self.detector = detector
        self._max_hands = max_hands

        self.sessions = {}
        self._slot = None
        self._cond = threading.Condition()
        self._stop_ev = threading.Event()
        self.view_lock = threading.Lock()
        self.view = {}          # track_id -> {"points": [...], "pen_down": bool}

    def submit(self, frame, boxes, timestamp):
        """frame BGR goc; boxes: {track_id: bbox} cua TAT CA mat dang thay (ca nguoi la)."""
        if frame is None:
            return
        with self._cond:
            self._slot = (frame, dict(boxes), float(timestamp))   # chi giu khung moi nhat
            self._cond.notify()

    def run(self):
        if self.detector is None:
            self.detector = make_mediapipe_detector(self._max_hands)
        import cv2
        while not self._stop_ev.is_set():
            with self._cond:
                if self._slot is None:
                    self._cond.wait(timeout=0.1)
                job, self._slot = self._slot, None
            if job is None:
                continue
            frame, boxes, t = job
            try:
                self._process(cv2, frame, boxes, t)
            except Exception as exc:
                import traceback
                print("GESTURE WORKER ERROR:", exc, flush=True)
                traceback.print_exc()

    def _process(self, cv2, frame, boxes, t):
        fh, fw = frame.shape[:2]
        small = cv2.flip(cv2.resize(frame, (WIDTH, HEIGHT)), 1)
        raw_hands = self.detector(small)

        hands = []
        for lm in raw_hands:
            size, _ = hand_metrics(lm)
            hands.append({"lm": lm, "size": size,
                          "wrist": (lm[0][0] * WIDTH, lm[0][1] * HEIGHT)})

        boxes_hs = {tid: box_to_hand_space(b, fw, fh) for tid, b in boxes.items()}
        prev = {tid: s.last_wrist for tid, s in self.sessions.items()
                if s.last_wrist is not None}
        owner = assign_hands_to_tracks(hands, boxes_hs, prev)

        authorized = {tid for tid in boxes.keys() if self.auth.is_authorized(tid)}

        for tid in list(self.sessions):
            if tid not in authorized:
                del self.sessions[tid]          # thu hoi quyen => huy net dang ve

        # First-Pinch Lock: neu co 1 thanh vien dang ve thi khoa quyen cho nguoi do
        active_master = getattr(self, "_active_master_tid", None)
        if active_master is not None:
            ms = self.sessions.get(active_master)
            if active_master not in authorized or ms is None or (not ms.pen_down and not ms.pending_predict):
                active_master = None
                self._active_master_tid = None

        view = {}
        any_drawing_now = False
        stroke_just_finished = False
        for tid in authorized:
            session = self.sessions.setdefault(tid, PenSession())
            if active_master is not None and tid != active_master:
                session.reset()
                view[tid] = {
                    "points": [],
                    "canvas": None,
                    "pen_down": False,
                    "cursor": None,
                    "standby": True,
                    "name": self.auth.name_of(tid),
                }
                continue

            idx = owner.get(tid)
            lm = hands[idx]["lm"] if idx is not None else None
            stroke = session.update(lm, t)

            if active_master is None and session.pen_down:
                active_master = tid
                self._active_master_tid = tid

            if session.pen_down or session.pending_predict:
                any_drawing_now = True

            view[tid] = {
                "points": list(session.norm_points),
                "canvas": session.canvas.copy(),
                "pen_down": session.pen_down,
                "cursor": session.cursor,
                "standby": False,
                "name": self.auth.name_of(tid),
            }
            if stroke is not None:
                stroke_just_finished = True
                self._active_master_tid = None
                self.dispatcher.on_stroke(tid, stroke)

        self._is_actively_drawing = any_drawing_now
        if stroke_just_finished:
            self._stroke_finished_event = True

        with self.view_lock:
            self.view = view
        self._hud_diag = "Hands:{} | Auth:{} | Boxes:{}".format(len(raw_hands), len(authorized), len(boxes))

    def draw_overlay(self, frame):
        """Ve con tro tay, net dang ve va ket qua nhan dien chu len khung goc."""
        import cv2
        fh, fw = frame.shape[:2]
        with self.view_lock:
            view = dict(self.view)

        y_hud = 36
        diag = getattr(self, "_hud_diag", "Worker: INIT")
        if not view:
            cv2.putText(frame, "AIR-DRAW ({}) - Cho *AUTH*...".format(diag), (16, y_hud),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

        for tid, v in view.items():
            pts = v["points"]
            cursor = v.get("cursor")
            pen_down = v.get("pen_down", False)
            uname = v.get("name", "ID:{}".format(tid))

            # 1. Ghep truc tiep canvas net ve Bezier cua StrokePainter (giong recognize_airdraw_web.py)
            canvas = v.get("canvas")
            if canvas is not None:
                c_resized = cv2.resize(canvas, (fw, fh), interpolation=cv2.INTER_LINEAR)
                mask = c_resized[:, :, 1] > 10
                frame[mask] = c_resized[mask]

            # 2. Ve con tro dau ngon tay (giong recognize_airdraw_web.py)
            if cursor is not None:
                cx = int(cursor[0] * fw / WIDTH)
                cy = int(cursor[1] * fh / HEIGHT)
                color = (0, 0, 255) if pen_down else (0, 255, 255)
                cv2.circle(frame, (cx, cy), 9 if pen_down else 7, color, -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 13, (255, 255, 255), 2, cv2.LINE_AA)
                state_txt = "DRAWING" if pen_down else "READY (Chum ngon de ve)"
            else:
                state_txt = "Dua tay vao khung hinh"

            cv2.putText(frame, "[{}] {}".format(uname, state_txt), (16, y_hud),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            y_hud += 30

        # 3. Hien thi chu cai vua nhan dien duoc o goc tren ben phai/duoi HUD
        if self.dispatcher.events:
            last_ev = self.dispatcher.events[-1]
            if time.time() - last_ev["time"] < 4.0:
                res_txt = "PREDICT [{}]: {} ({:.0f}%) [{}]".format(
                    last_ev["name"], last_ev["letter"], last_ev["conf"] * 100.0, last_ev["reason"]
                )
                cv2.putText(frame, res_txt, (16, y_hud + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2, cv2.LINE_AA)

    def close(self):
        self._stop_ev.set()
        self.join(timeout=2.0)
        close = getattr(self.detector, "close", None)
        if close:
            close()