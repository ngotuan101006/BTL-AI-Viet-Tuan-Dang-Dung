from collections import OrderedDict
import cv2
import numpy as np


class OpticalFlowTrackerV2(object):

    def __init__(
        self,
        min_points=6,
        max_corners=60,
        refresh_below=20,
        roi_margin=0.75,
        fb_threshold=1.5,
        max_scale_step=0.25,
        gray_cache_size=3
    ):
        self.min_points = int(min_points)
        self.max_corners = int(max_corners)
        self.refresh_below = int(refresh_below)
        self.roi_margin = float(roi_margin)
        self.fb_threshold = float(fb_threshold)
        self.max_scale_step = float(max_scale_step)
        self.gray_cache_size = max(1, int(gray_cache_size))

        self.states = {}
        self._gray_cache = OrderedDict()

        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=2,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                15,
                0.03
            )
        )

    def _gray(self, frame):
        """Doi sang xam 1 lan cho moi frame (dung chung cho moi track)."""
        if frame.ndim == 2:
            return frame

        key = id(frame)
        hit = self._gray_cache.get(key)

        if hit is not None and hit[0] is frame:
            self._gray_cache.move_to_end(key)
            return hit[1]

        if frame.shape[2] == 4:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        self._gray_cache[key] = (frame, gray)

        while len(self._gray_cache) > self.gray_cache_size:
            self._gray_cache.popitem(last=False)

        return gray

    @staticmethod
    def _clip_box(box, width, height):
        try:
            b = np.asarray(box, dtype=np.float32).reshape(4)
        except (TypeError, ValueError):
            return None

        if not np.all(np.isfinite(b)):
            return None

        x1, y1, x2, y2 = b.tolist()

        x1 = max(0, min(width - 1, int(round(x1))))
        y1 = max(0, min(height - 1, int(round(y1))))
        x2 = max(0, min(width, int(round(x2))))
        y2 = max(0, min(height, int(round(y2))))

        if x2 - x1 < 8 or y2 - y1 < 8:
            return None

        return [x1, y1, x2, y2]

    def _roi_rect(self, box, width, height):
        """ROI = bbox mo rong; du rong de bat chuyen dong giua 2 frame."""
        x1, y1, x2, y2 = [int(v) for v in box]
        margin = max(24, int(self.roi_margin * max(x2 - x1, y2 - y1)))

        return (
            max(0, x1 - margin),
            max(0, y1 - margin),
            min(width, x2 + margin),
            min(height, y2 + margin)
        )

    def _detect_points(self, gray, box):
        h, w = gray.shape
        clipped = self._clip_box(box, w, h)

        if clipped is None:
            return None

        x1, y1, x2, y2 = clipped
        margin = 4
        ox = max(0, x1 - margin)
        oy = max(0, y1 - margin)
        ex = min(w, x2 + margin)
        ey = min(h, y2 + margin)

        roi = gray[oy:ey, ox:ex]
        mask = np.zeros(roi.shape, dtype=np.uint8)
        mask[y1 - oy:y2 - oy, x1 - ox:x2 - ox] = 255

        points = cv2.goodFeaturesToTrack(
            roi,
            maxCorners=self.max_corners,
            qualityLevel=0.02,
            minDistance=8,
            mask=mask
        )

        if points is None:
            return None

        points = points.reshape(-1, 2).astype(np.float32)
        points += np.array([ox, oy], dtype=np.float32)
        return points

    def anchor(self, track_id, frame, box):
        if frame is None or frame.size == 0:
            self.states.pop(track_id, None)
            return False

        gray = self._gray(frame)
        h, w = gray.shape
        clipped = self._clip_box(box, w, h)

        if clipped is None:
            self.states.pop(track_id, None)
            return False

        points = self._detect_points(gray, clipped)

        if points is None or len(points) < self.min_points:
            self.states.pop(track_id, None)
            return False

        self.states[track_id] = {
            "gray": gray,
            "box": np.asarray(clipped, dtype=np.float32),
            "points": points,
            "shape": (h, w)
        }
        return True

    def _drop(self, track_id):
        self.states.pop(track_id, None)
        return None

    def update(self, track_id, frame):
        state = self.states.get(track_id)

        if state is None or frame is None or frame.size == 0:
            return None

        gray = self._gray(frame)
        h, w = gray.shape

        if state["shape"] != (h, w):
            return self._drop(track_id)

        old_points = state["points"]

        if old_points is None or len(old_points) < self.min_points:
            return self._drop(track_id)

        old_box = state["box"]
        rx1, ry1, rx2, ry2 = self._roi_rect(old_box, w, h)

        if rx2 - rx1 < 32 or ry2 - ry1 < 32:
            return self._drop(track_id)

        prev_roi = state["gray"][ry1:ry2, rx1:rx2]
        curr_roi = gray[ry1:ry2, rx1:rx2]
        offset = np.array([rx1, ry1], dtype=np.float32)

        p0_roi = (old_points - offset).reshape(-1, 1, 2).astype(np.float32)

        p1_roi, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_roi, curr_roi, p0_roi, None, **self.lk_params
        )

        if p1_roi is None or status is None:
            return self._drop(track_id)

        good = status.reshape(-1) == 1

        if self.fb_threshold > 0.0 and good.any():
            back, back_status, _ = cv2.calcOpticalFlowPyrLK(
                curr_roi, prev_roi, p1_roi, None, **self.lk_params
            )

            if back is None or back_status is None:
                return self._drop(track_id)

            fb_error = np.linalg.norm(
                back.reshape(-1, 2) - p0_roi.reshape(-1, 2), axis=1
            )
            good &= back_status.reshape(-1) == 1
            good &= fb_error < self.fb_threshold

        p0 = p0_roi.reshape(-1, 2)[good] + offset
        p1 = p1_roi.reshape(-1, 2)[good] + offset

        finite = np.isfinite(p0).all(axis=1) & np.isfinite(p1).all(axis=1)
        p0 = p0[finite]
        p1 = p1[finite]

        if len(p1) < self.min_points:
            return self._drop(track_id)

        dx, dy = np.median(p1 - p0, axis=0)
        predicted = old_box + np.array([dx, dy, dx, dy], dtype=np.float32)
        scale_used = 1.0

        if len(p0) >= max(self.min_points, 8):
            matrix, inliers = cv2.estimateAffinePartial2D(
                p0.reshape(-1, 1, 2),
                p1.reshape(-1, 1, 2),
                method=cv2.RANSAC,
                ransacReprojThreshold=3.0
            )

            if matrix is not None and inliers is not None:
                inlier_mask = inliers.reshape(-1) == 1
                scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))

                if (
                    int(inlier_mask.sum()) >= self.min_points
                    and abs(scale - 1.0) <= self.max_scale_step
                ):
                    cx = 0.5 * (float(old_box[0]) + float(old_box[2]))
                    cy = 0.5 * (float(old_box[1]) + float(old_box[3]))
                    new_cx = matrix[0, 0] * cx + matrix[0, 1] * cy + matrix[0, 2]
                    new_cy = matrix[1, 0] * cx + matrix[1, 1] * cy + matrix[1, 2]
                    half_w = 0.5 * (float(old_box[2]) - float(old_box[0])) * scale
                    half_h = 0.5 * (float(old_box[3]) - float(old_box[1])) * scale

                    predicted = np.array(
                        [
                            new_cx - half_w, new_cy - half_h,
                            new_cx + half_w, new_cy + half_h
                        ],
                        dtype=np.float32
                    )
                    scale_used = scale
                    p1 = p1[inlier_mask]

        clipped = self._clip_box(predicted, w, h)

        if clipped is None:
            return self._drop(track_id)

        x1, y1, x2, y2 = clipped
        inside = (
            (p1[:, 0] >= x1) & (p1[:, 0] < x2) &
            (p1[:, 1] >= y1) & (p1[:, 1] < y2)
        )
        p1 = p1[inside]

        if len(p1) < self.min_points:
            return self._drop(track_id)

        if len(p1) < self.refresh_below:
            fresh = self._detect_points(gray, clipped)

            if fresh is not None and len(fresh) > 0:
                nearest = np.linalg.norm(
                    fresh[:, None, :] - p1[None, :, :], axis=2
                ).min(axis=1)
                fresh = fresh[nearest > 6.0]

                if len(fresh) > 0:
                    p1 = np.vstack([p1, fresh])[:self.max_corners]

        state["gray"] = gray
        state["box"] = np.asarray(clipped, dtype=np.float32)
        state["points"] = np.ascontiguousarray(p1, dtype=np.float32)

        return {
            "box": state["box"].tolist(),
            "points": int(len(p1)),
            "scale": scale_used,
            "source": "OPTICAL_FLOW"
        }

    def remove(self, track_id):
        self.states.pop(track_id, None)

    def clear(self):
        self.states.clear()
        self._gray_cache.clear()