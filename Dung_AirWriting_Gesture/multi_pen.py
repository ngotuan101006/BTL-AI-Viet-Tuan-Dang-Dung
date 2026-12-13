"""Bo loc muot 1-Euro, phat hien chum ngon & ve net chuan 100% theo recognize_airdraw_web.py v5.1."""
import math
import cv2
import numpy as np

WIDTH = 480
HEIGHT = 270

PINCH_RATIO_ON = 0.34
PINCH_RATIO_OFF = 0.56
PINCH_CONFIRM_ON = 2
PINCH_CONFIRM_OFF = 3

EURO_MIN_CUTOFF = 1.2
EURO_BETA = 0.02
EURO_D_CUTOFF = 1.0

MAX_GAP_SEC = 0.35
MAX_JUMP_PX = 90
MIN_MOVE_PX = 1.5
MIN_PEN_DOWN_FRAMES = 5
AUTO_PREDICT_DELAY = 2.20

BRUSH_SIZE = 4
DRAW_COLOR = (0, 255, 0)


class PinchDetector(object):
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


class OneEuroFilter(object):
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


class StrokePainter(object):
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
            cv2.circle(
                self.canvas,
                (int(round(p[0])), int(round(p[1]))),
                BRUSH_SIZE // 2,
                DRAW_COLOR,
                -1,
                cv2.LINE_AA,
            )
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


def _chaikin_smooth(pts, iters=2):
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) < 3:
        return arr.tolist()
    for _ in range(iters):
        if len(arr) < 3:
            break
        q = 0.75 * arr[:-1] + 0.25 * arr[1:]
        r = 0.25 * arr[:-1] + 0.75 * arr[1:]
        out = np.empty((2 * len(q) + 2, 2), dtype=np.float32)
        out[0] = arr[0]
        out[1:-1:2] = q
        out[2:-1:2] = r
        out[-1] = arr[-1]
        arr = out
    return arr.tolist()


def _xy(pt):
    return (pt[0], pt[1]) if isinstance(pt, (tuple, list)) else (pt.x, pt.y)

def hand_metrics(lm):
    """Tinh kich thuoc ban tay va ty le chum ngon cai - ngon tro (anh da lat guong)."""
    def px(a, b):
        ax, ay = _xy(lm[a])
        bx, by = _xy(lm[b])
        return math.hypot((ax - bx) * WIDTH, (ay - by) * HEIGHT)
    hand_size = max(px(5, 17), 0.75 * px(0, 9))
    ratio = px(4, 8) / max(hand_size, 1e-6)
    return hand_size, ratio


class PenSession(object):
    """Trang thai ve cua mot nguoi - dong bo 100% voi LiveRecognizerApp.process()."""

    def __init__(self, auto_delay=AUTO_PREDICT_DELAY):
        self.auto_delay = auto_delay
        self.last_wrist = None
        self.canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.pinch = PinchDetector()
        self.smoother = OneEuroFilter(EURO_MIN_CUTOFF, EURO_BETA, EURO_D_CUTOFF)
        self.painter = StrokePainter(self.canvas)
        self.reset()

    def reset(self):
        self.canvas[:] = 0
        self.pinch.reset()
        self.smoother.reset()
        self.painter.pts = []
        self.norm_points = []
        self.pending = []
        self.last_raw = None
        self.last_hand_t = None
        self.last_pen_up_t = None
        self.pending_predict = False
        self.outliers = 0
        self.cursor = None
        self.missed_count = 0
        self.pen_down = False

    def update(self, lm, t):
        pen_down = False

        if self.last_hand_t is not None and (t - self.last_hand_t) > MAX_GAP_SEC:
            self.painter.finish(add_tail=False)
            self.pinch.reset()
            self.smoother.reset()
            self.last_raw = None
            self.last_hand_t = None
            self.cursor = None

        if lm is not None:
            self.missed_count = 0
            self.last_hand_t = t
            wx, wy = _xy(lm[0])
            self.last_wrist = (wx, wy)

            _, detect_ratio = hand_metrics(lm)
            was_active = self.pinch.active
            pen_down = self.pinch.update(detect_ratio)

            tx, ty = _xy(lm[4])
            ix, iy = _xy(lm[8])

            raw = (
                min(WIDTH - 1.0, max(0.0, 0.5 * (tx + ix) * WIDTH)),
                min(HEIGHT - 1.0, max(0.0, 0.5 * (ty + iy) * HEIGHT)),
            )

            jumped = (
                self.last_raw is not None
                and math.hypot(raw[0] - self.last_raw[0], raw[1] - self.last_raw[1]) > MAX_JUMP_PX
            )
            if jumped and self.outliers == 0:
                self.outliers = 1
            else:
                if jumped:
                    self.painter.finish(add_tail=False)
                    self.smoother.reset()
                self.outliers = 0
                self.last_raw = raw
                self.cursor = self.smoother.update(raw[0], raw[1], t)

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
                    self.last_pen_up_t = t
                    self.pending_predict = True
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
                        self.last_pen_up_t = t
                        self.pending_predict = True

        self.pen_down = pen_down

        if self.pending_predict and not pen_down and self.last_pen_up_t is not None:
            if (t - self.last_pen_up_t) >= self.auto_delay:
                pts_out = list(self.norm_points)
                self.reset()
                if len(pts_out) < MIN_PEN_DOWN_FRAMES:
                    return None
                return pts_out
        return None
