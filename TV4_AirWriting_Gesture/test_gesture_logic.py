"""Test logic khong can camera/mediapipe: nhieu nguoi, spoof, nguoi la, thu hoi quyen."""
import numpy as np
from command_map import LogSink, LETTER_CODES
from auth_manager import AuthManager
from gesture_system import GestureWorker, CommandDispatcher, assign_hands_to_tracks, box_to_hand_space
from multi_pen import WIDTH, HEIGHT


class FakeRecognizer:
    def predict(self, pts):
        return ("D", 0.99, {}) if len(pts) >= 5 else ("NONE", 0.0, {})


def make_hand(cx, cy, pinch):
    lm = [(cx, cy)] * 21
    lm = list(lm)
    lm[0] = (cx, cy + 0.1)
    lm[9] = (cx, cy)
    lm[5] = (cx - 0.04, cy)
    lm[17] = (cx + 0.04, cy)
    if pinch:
        lm[4] = (cx, cy - 0.05); lm[8] = (cx, cy - 0.05)
    else:
        lm[4] = (cx - 0.05, cy - 0.05); lm[8] = (cx + 0.05, cy - 0.05)
    return lm


class FakeScene:
    """detector gia: tra ve cac tay theo kich ban."""
    def __init__(self):
        self.hands = []
    def __call__(self, img):
        return self.hands


def run(scene_fn, auth, boxes, steps=60):
    sink = LogSink()
    disp = CommandDispatcher(FakeRecognizer(), auth, sink, global_cooldown=0.0)
    scene = FakeScene()
    w = GestureWorker.__new__(GestureWorker)
    import threading
    w.auth, w.dispatcher, w.detector = auth, disp, scene
    w.sessions = {}; w.view_lock = threading.Lock(); w.view = {}
    import cv2
    frame = np.zeros((720, 1280, 3), np.uint8)
    t = 100.0
    for k in range(steps):
        t += 1 / 30.0
        scene.hands = scene_fn(k)
        auth.update(t, INFOS)
        w._process(cv2, frame, boxes, t)
    return sink


# Mat A ben phai khung hinh (anh goc), mat B ben trai
BOXES = {1: (900, 150, 1060, 350), 2: (200, 150, 360, 350)}
# khong gian tay (lat guong): mat1 tam x~112px(0.23), mat2 tam x~375px(0.78)
def stroke_hands(cx, k):
    # 0..11 kep tay ve, 12..15 mo tay, sau do khong co tay
    if k < 12:
        return [make_hand(cx + 0.004 * k, 0.72, True)]
    if k < 16:
        return [make_hand(cx + 0.05, 0.72, False)]
    return []

INFOS = []

def case(title, infos, scene_fn, expect_sent):
    global INFOS
    INFOS = infos
    auth = AuthManager(hold_sec=0.1)
    sink = run(scene_fn, auth, BOXES)
    got = len(sink.history)
    ok = (got == expect_sent)
    print("{} {} (gui {} lenh, ky vong {})\n".format("PASS" if ok else "FAIL", title, got, expect_sent))
    return ok


results = []
real_a = {"track_id": 1, "name": "A", "label": "REAL", "occluded": False}
spoof_b = {"track_id": 2, "name": "B", "label": "SPOOF", "occluded": False}
unk_b = {"track_id": 2, "name": "UNKNOWN", "label": "REAL", "occluded": False}
real_b = {"track_id": 2, "name": "B", "label": "REAL", "occluded": False}

results.append(case("1) Thanh vien that ve chu D", [real_a], lambda k: stroke_hands(0.23, k), 1))
results.append(case("2) Mat dung spoof (anh) ve chu", [spoof_b], lambda k: stroke_hands(0.78, k), 0))
results.append(case("3) Nguoi la ve chu", [unk_b], lambda k: stroke_hands(0.78, k), 0))
results.append(case("4) A hop le + B spoof, CHI tay B ve", [real_a, spoof_b], lambda k: stroke_hands(0.78, k), 0))
results.append(case("5) A hop le + B la, CHI tay A ve", [real_a, unk_b], lambda k: stroke_hands(0.23, k), 1))
results.append(case("6) A va B deu hop le, ca hai cung ve", [real_a, real_b],
                    lambda k: stroke_hands(0.23, k) + stroke_hands(0.78, k), 2))
results.append(case("7) A bi occluded (che khuat) khi ve", [dict(real_a, occluded=True)], lambda k: stroke_hands(0.23, k), 0))

# 8) thu hoi quyen giua chung: A hop le roi chuyen SPOOF o frame 8
class Flip:
    pass
auth = AuthManager(hold_sec=0.1)
sink = LogSink()
disp = CommandDispatcher(FakeRecognizer(), auth, sink, global_cooldown=0.0)
scene = FakeScene()
import threading, cv2
w = GestureWorker.__new__(GestureWorker)
w.auth, w.dispatcher, w.detector = auth, disp, scene
w.sessions = {}; w.view_lock = threading.Lock(); w.view = {}
t = 100.0
frame = np.zeros((720, 1280, 3), np.uint8)
for k in range(60):
    t += 1 / 30.0
    scene.hands = stroke_hands(0.23, k)
    auth.update(t, [real_a] if k < 8 else [dict(real_a, label="SPOOF")])
    w._process(cv2, frame, {1: BOXES[1]}, t)
ok = len(sink.history) == 0
print("{} 8) Doi sang SPOOF giua luc ve => huy net (gui {} lenh)".format("PASS" if ok else "FAIL", len(sink.history)))
results.append(ok)

# 9) kiem tra byte
ok = LETTER_CODES["D"].hex().upper() == "5CAC" and LETTER_CODES["T"].hex().upper() == "2832" \
     and LETTER_CODES["Z"].hex().upper() == "EC5F" and LETTER_CODES["B"].hex().upper() == "E3A0"
print("{} 9) Bang ma byte D/T/Z/B".format("PASS" if ok else "FAIL"))
results.append(ok)

print("\nTONG: {}/{} PASS".format(sum(results), len(results)))