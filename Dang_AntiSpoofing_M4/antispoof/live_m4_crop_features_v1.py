import cv2
import time
import numpy as np

from antispoof.features_sqpnp_v1 import (
    create_face_mesh,
    extract_face_features
)

from antispoof.scrfd_features_sqpnp_v1 import (
    PADDING_RATIO,
    MIN_CROP_SIZE,
    map_bbox_to_original
)

MARGIN = 0.10
CROP_SIZE = 128


def prepare_face_roi(frame, box):
    """Cat ROI SCRFD, giu padding va transform nhu pipeline cu."""
    if frame is None:
        return None, None

    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]

    box_width = x2 - x1
    box_height = y2 - y1

    if box_width <= 0 or box_height <= 0:
        return None, None

    pad_x = box_width * PADDING_RATIO
    pad_y = box_height * PADDING_RATIO

    x1 = max(0, int(x1 - pad_x))
    y1 = max(0, int(y1 - pad_y))
    x2 = min(width, int(x2 + pad_x))
    y2 = min(height, int(y2 + pad_y))

    if x2 <= x1 or y2 <= y1:
        return None, None

    crop = frame[y1:y2, x1:x2].copy()
    if crop.size == 0:
        return None, None

    crop_height, crop_width = crop.shape[:2]
    scale = max(
        1.0,
        MIN_CROP_SIZE / float(min(crop_height, crop_width))
    )

    transform = {
        "x1": x1,
        "y1": y1,
        "scale": scale,
        "crop_width": crop_width,
        "crop_height": crop_height
    }

    return crop, transform


def prepare_quality_roi(frame, bbox):
    """Cat quality ROI theo dung cong thuc cua extractor cu."""
    if frame is None:
        return None

    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = x2 - x1
    bh = y2 - y1

    if bw <= 1 or bh <= 1:
        return None

    side = max(bw, bh) * (1.0 + 2.0 * MARGIN)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    left = int(cx - side / 2.0)
    right = int(cx + side / 2.0)
    top = int(cy - side / 2.0)
    bottom = int(cy + side / 2.0)

    height, width = frame.shape[:2]
    left = max(0, left)
    right = min(width, right)
    top = max(0, top)
    bottom = min(height, bottom)

    if right <= left or bottom <= top:
        return None

    crop = frame[top:bottom, left:right].copy()
    if crop.size == 0:
        return None

    return crop


def extract_quality_from_roi(crop):
    """Tinh 5 quality features tu ROI goc."""
    if crop is None or crop.size == 0:
        raise ValueError("Quality ROI rong")

    crop = cv2.resize(
        crop,
        (CROP_SIZE, CROP_SIZE),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    sharpness = cv2.Laplacian(
        gray, cv2.CV_64F
    ).var()

    brightness = gray.mean()
    contrast = gray.std()

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)

    return {
        "sharpness_lap": float(sharpness),
        "brightness": float(brightness),
        "contrast": float(contrast),
        "gradient_mean": float(magnitude.mean()),
        "gradient_std": float(magnitude.std())
    }


class M4CropFeatureExtractorV1(object):

    def __init__(self):
        self.last_batch_errors = {}
        self.last_batch_timing = {}

        self.face_mesh = create_face_mesh(
            static_image_mode=True,
            max_num_faces=1
        )

    def _record_timing(self, name, elapsed_ms):
        item = self.last_batch_timing.setdefault(name, [0.0, 0])
        item[0] += elapsed_ms
        item[1] += 1

    def extract_prepared(self, face_roi, transform, quality_roi):
        if (
            face_roi is None
            or transform is None
            or quality_roi is None
        ):
            return None

        total_start = time.perf_counter()

        # Resize trong worker, dung cung scale va INTER_CUBIC nhu cu.
        t0 = time.perf_counter()
        crop_height, crop_width = face_roi.shape[:2]
        scale = transform["scale"]

        if scale > 1.0:
            new_width = int(round(crop_width * scale))
            new_height = int(round(crop_height * scale))

            crop = cv2.resize(
                face_roi,
                (new_width, new_height),
                interpolation=cv2.INTER_CUBIC
            )
        else:
            crop = face_roi

        final_transform = dict(transform)
        final_transform["crop_width"] = crop.shape[1]
        final_transform["crop_height"] = crop.shape[0]

        self._record_timing(
            "CROP_RESIZE",
            (time.perf_counter() - t0) * 1000.0
        )

        t0 = time.perf_counter()
        face_features = extract_face_features(
            crop,
            self.face_mesh,
            timing=self.last_batch_timing
        )

        if not face_features:
            return None

        best_face = None
        best_area = -1.0

        for face in face_features:
            bbox = face.get("bbox")
            if bbox is None or len(bbox) != 4:
                continue

            x1, y1, x2, y2 = bbox
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)

            if area > best_area:
                best_area = area
                best_face = face

        if best_face is None:
            return None

        ear = float(best_face["ear"])
        mar = float(best_face["mar"])
        yaw = best_face["yaw_deg"]

        if yaw is None:
            return None

        yaw = float(yaw)
        if not np.isfinite([ear, mar, yaw]).all():
            return None

        original_bbox = map_bbox_to_original(
            best_face["bbox"],
            final_transform
        )

        self._record_timing(
            "FACEMESH",
            (time.perf_counter() - t0) * 1000.0
        )

        t0 = time.perf_counter()
        quality = extract_quality_from_roi(quality_roi)

        self._record_timing(
            "QUALITY",
            (time.perf_counter() - t0) * 1000.0
        )

        result = {
            "ear": ear,
            "mar": mar,
            "yaw_deg": yaw,
            "bbox": original_bbox
        }
        result.update(quality)

        values = [
            result["ear"],
            result["mar"],
            result["yaw_deg"],
            result["sharpness_lap"],
            result["brightness"],
            result["contrast"],
            result["gradient_mean"],
            result["gradient_std"]
        ]

        if not np.isfinite(values).all():
            return None

        self._record_timing(
            "TOTAL",
            (time.perf_counter() - total_start) * 1000.0
        )

        return result

    def close(self):
        if self.face_mesh is not None:
            self.face_mesh.close()
            self.face_mesh = None
