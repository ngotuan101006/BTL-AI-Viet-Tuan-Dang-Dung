import math
import cv2
import numpy as np

CLASSES = ["D", "T", "Z", "B", "NONE"]

class LowPassFilter:
    def __init__(self, alpha):
        self.alpha, self.y, self.s = alpha, None, None

    def filter(self, val, alpha=None):
        if alpha is not None:
            self.alpha = alpha
        self.s = val if self.y is None else self.alpha * val + (1.0 - self.alpha) * self.s
        self.y = val
        return self.s

class OneEuroFilter:
    def __init__(self, freq=30.0, mincutoff=1.2, beta=0.08, dcutoff=1.0):
        self.freq, self.mincutoff, self.beta, self.dcutoff = freq, mincutoff, beta, dcutoff
        self.x = LowPassFilter(self._alpha(mincutoff))
        self.dx = LowPassFilter(self._alpha(dcutoff))

    def _alpha(self, cutoff):
        te = 1.0 / self.freq
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x):
        dx = 0.0 if self.x.y is None else (x - self.x.y) * self.freq
        edx = self.dx.filter(dx, alpha=self._alpha(self.dcutoff))
        return self.x.filter(x, alpha=self._alpha(self.mincutoff + self.beta * abs(edx)))

def normalize_and_extract_features(raw_points, num_samples=64):
    pts = np.asarray(raw_points, dtype=np.float32)
    if len(pts) < 6:
        return None, None

    if np.max(pts) > 2.0:
        pts = pts.copy()
        pts[:, 0] /= 480.0
        pts[:, 1] /= 270.0

    fx, fy = OneEuroFilter(), OneEuroFilter()
    smooth = np.column_stack([[fx(p[0]) for p in pts], [fy(p[1]) for p in pts]]).astype(np.float32)

    filtered = [smooth[0]]
    for p in smooth[1:]:
        if np.linalg.norm(p - filtered[-1]) > 0.003:
            filtered.append(p)
    filtered = np.asarray(filtered, dtype=np.float32)

    path_len = np.sum(np.linalg.norm(np.diff(filtered, axis=0), axis=1)) if len(filtered) > 1 else 0.0
    if len(filtered) < 5 or path_len < 0.05:
        return None, None

    span = filtered.max(axis=0) - filtered.min(axis=0)
    w, h = float(span[0]), float(span[1])
    if w < 1e-4 or h < 1e-4 or (w / h) > 3.5 or (h / w) > 4.5:
        return None, None

    min_xy, max_xy = filtered.min(axis=0), filtered.max(axis=0)
    center = (min_xy + max_xy) / 2.0
    scale = max(max(max_xy - min_xy) / 2.0, 1e-5)
    norm_pts = (filtered - center) / scale

    cum_len = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(norm_pts, axis=0), axis=1))])
    t_len = np.linspace(0.0, cum_len[-1], num_samples)
    res = np.column_stack([
        np.interp(t_len, cum_len, norm_pts[:, 0]),
        np.interp(t_len, cum_len, norm_pts[:, 1])
    ]).astype(np.float32)

    vel = np.diff(res, axis=0, prepend=res[0:1])
    dx, dy = vel[:, 0], vel[:, 1]
    speed = np.sqrt(dx**2 + dy**2)
    ang = np.arctan2(dy, dx)
    seq_feat = np.stack([res[:, 0], res[:, 1], dx, dy, np.sin(ang), np.cos(ang), speed], axis=-1).astype(np.float32)

    canvas = np.zeros((64, 64), dtype=np.uint8)
    px = np.clip(((res[:, 0] * 0.8 + 1.0) * 0.5 * 63).astype(np.int32), 2, 61)
    py = np.clip(((res[:, 1] * 0.8 + 1.0) * 0.5 * 63).astype(np.int32), 2, 61)
    for i in range(num_samples - 1):
        cv2.line(canvas, (px[i], py[i]), (px[i+1], py[i+1]), int(90 + 165 * i / (num_samples - 1)), 2, cv2.LINE_AA)
    img_2d = cv2.GaussianBlur(canvas, (3, 3), 0).astype(np.float32) / 255.0

    return seq_feat, img_2d

def _passes_geometry_check(label, seq_feat):
    """Kiem tra dau van tay hinh hoc cua tung chu cai de loai bo net ve lung tung."""
    res = seq_feat[:, :2]
    dx, dy = seq_feat[1:, 2], seq_feat[1:, 3]

    ang = np.arctan2(dy, dx)
    d_ang = np.abs(np.arctan2(np.sin(np.diff(ang)), np.cos(np.diff(ang))))
    total_turn = float(np.sum(d_ang))

    plen = float(np.sum(np.linalg.norm(np.diff(res, axis=0), axis=1)))
    diag = float(np.linalg.norm(res.max(axis=0) - res.min(axis=0)))
    ratio = plen / max(diag, 1e-5)

    zc_x = int(np.sum(np.diff(np.sign(dx[np.abs(dx) > 0.015])) != 0))
    zc_y = int(np.sum(np.diff(np.sign(dy[np.abs(dy) > 0.015])) != 0))

    sx, sy = float(res[0, 0]), float(res[0, 1])
    ex, ey = float(res[-1, 0]), float(res[-1, 1])

    if label == "T":
        return (
            1.25 <= ratio <= 1.98
            and 4.5 <= total_turn <= 12.0
            and 1 <= zc_x <= 3
            and zc_y <= 5
            and sx <= -0.20 and sy <= -0.20
            and -0.35 <= ex <= 0.60 and ey >= 0.80
        )
    if label == "Z":
        v1 = res[4:-4] - res[:-8]
        v2 = res[8:] - res[4:-4]
        n1, n2 = np.linalg.norm(v1, axis=1), np.linalg.norm(v2, axis=1)
        valid = (n1 > 0.05) & (n2 > 0.05)
        cos_a = np.sum(v1[valid] * v2[valid], axis=1) / (n1[valid] * n2[valid])
        sharp_corners = int(np.sum(np.diff((cos_a < 0.52).astype(int), prepend=0) == 1))
        return (
            1.45 <= ratio <= 2.35
            and 4.5 <= total_turn <= 18.0
            and sharp_corners == 2
            and sx <= -0.10 and ex >= 0.10
            and ey >= -0.25
        )
    if label == "D":
        return (
            2.15 <= ratio <= 4.30
            and 6.5 <= total_turn <= 19.0
            and zc_x <= 5 and zc_y <= 7
            and sx <= 0.05
        )
    if label == "B":
        return (
            2.05 <= ratio <= 4.20
            and 10.0 <= total_turn <= 28.0
            and 2 <= zc_x <= 7
            and sx <= 0.10
        )
    return False

class AirLetterRecognizer:
    def __init__(self, onnx_path="airletters_hybrid_v5_4d.onnx", conf_thresh=0.90, min_logit=4.8):
        self.net = cv2.dnn.readNetFromONNX(onnx_path)
        self.conf_thresh = max(float(conf_thresh), 0.90)
        self.min_logit = float(min_logit)

        self.w0 = self.net.getParam("onnx_node!node_linear", 0).astype(np.float32)
        self.b0 = self.net.getParam("onnx_node!node_linear", 1).reshape(-1).astype(np.float32)
        self.w1 = self.net.getParam("onnx_node!node_linear_1", 0).astype(np.float32)
        self.b1 = self.net.getParam("onnx_node!node_linear_1", 1).reshape(-1).astype(np.float32)

    def predict(self, raw_points):
        seq_feat, img_2d = normalize_and_extract_features(raw_points, num_samples=64)
        if seq_feat is None:
            return "NONE", 0.0, {"NONE": 1.0}

        seq_blob = np.transpose(seq_feat, (1, 0))[np.newaxis, :, np.newaxis, :].astype(np.float32)
        img_blob = img_2d[np.newaxis, np.newaxis, :, :].astype(np.float32)

        self.net.setInput(seq_blob, "seq_input")
        self.net.setInput(img_blob, "img_input")
        r3, r6 = self.net.forward(["onnx_node!node_relu_3", "onnx_node!node_relu_6"])

        feat = np.concatenate([r3.mean(axis=(2, 3))[0], r6.mean(axis=(2, 3))[0]], axis=0)
        h = np.maximum(0.0, feat @ self.w0.T + self.b0)
        logits = h @ self.w1.T + self.b1

        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)

        prob_dict = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
        sorted_probs = np.sort(probs)
        top_idx = int(np.argmax(probs))
        top_label = CLASSES[top_idx]
        top_prob = float(probs[top_idx])
        margin = float(sorted_probs[-1] - sorted_probs[-2])
        max_logit = float(np.max(logits))

        if (
            top_label == "NONE"
            or max_logit < self.min_logit
            or top_prob < self.conf_thresh
            or margin < 0.50
            or not _passes_geometry_check(top_label, seq_feat)
        ):
            return "NONE", top_prob, prob_dict

        return top_label, top_prob, prob_dict
