import os
import sys
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INFERENCE_DIR = os.path.join(ROOT, "07_RUNTIME", "inference")

if INFERENCE_DIR not in sys.path:
    sys.path.insert(0, INFERENCE_DIR)

import register_face as rf
from antispoof.features_sqpnp_v1 import create_face_mesh, extract_face_features

PADDING_RATIO = 0.10
MIN_CROP_SIZE = 512


def create_scrfd_detector():
    """Nap SCRFD TensorRT va cap phat bo nho."""
    engine, context = rf.load_engine(rf.DET_ENGINE)
    bindings, memories = rf.allocate_buffers(engine, context)

    return {
        "engine": engine,
        "context": context,
        "bindings": bindings,
        "memories": memories
    }


def close_scrfd_detector(detector):
    """Giai phong bo nho TensorRT."""
    if detector is not None:
        memories = detector.get("memories")
        if memories is not None:
            rf.release_buffers(memories)


def create_antispoof_mesh():
    """Face Mesh xu ly anh crop doc lap."""
    return create_face_mesh(
        static_image_mode=True,
        max_num_faces=2
    )


def crop_and_resize_face(frame, box):
    """
    Cat mot khuon mat theo SCRFD.
    Them padding 10%, phong to neu can de canh ngan >= 512 px.

    Tra ve:
      crop: anh khuon mat da xu ly
      transform: thong tin de doi toa do ve anh goc
    """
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

    if scale > 1.0:
        new_width = int(round(crop_width * scale))
        new_height = int(round(crop_height * scale))

        crop = cv2.resize(
            crop,
            (new_width, new_height),
            interpolation=cv2.INTER_CUBIC
        )

    transform = {
        "x1": x1,
        "y1": y1,
        "scale": scale,
        "crop_width": crop.shape[1],
        "crop_height": crop.shape[0]
    }

    return crop, transform


def map_bbox_to_original(bbox, transform):
    """Doi bbox tu anh crop ve toa do anh camera goc."""
    x1, y1, x2, y2 = bbox

    origin_x = transform["x1"]
    origin_y = transform["y1"]
    scale = transform["scale"]

    return [
        int(origin_x + x1 / scale),
        int(origin_y + y1 / scale),
        int(origin_x + x2 / scale),
        int(origin_y + y2 / scale)
    ]


def extract_frame_features(frame, detector, face_mesh):
    """
    Phat hien tat ca khuon mat bang SCRFD.
    Xu ly Face Mesh rieng tren tung khuon mat.

    Tra ve danh sach dac trung cua tung khuon mat.
    """
    if frame is None or frame.size == 0:
        return []

    boxes, scores, _ = rf.detect_faces(
        frame,
        detector["engine"],
        detector["context"],
        detector["bindings"],
        detector["memories"]
    )

    results = []

    for face_index, (box, score) in enumerate(zip(boxes, scores)):
        crop, transform = crop_and_resize_face(frame, box)

        if crop is None:
            continue

        face_features = extract_face_features(crop, face_mesh)

        for feature in face_features:
            result = dict(feature)

            result["face_index"] = face_index
            result["scrfd_score"] = float(score)
            result["scrfd_bbox"] = [float(v) for v in box]
            result["bbox"] = map_bbox_to_original(
                feature["bbox"],
                transform
            )
            result["crop_width"] = transform["crop_width"]
            result["crop_height"] = transform["crop_height"]

            results.append(result)

    return results
