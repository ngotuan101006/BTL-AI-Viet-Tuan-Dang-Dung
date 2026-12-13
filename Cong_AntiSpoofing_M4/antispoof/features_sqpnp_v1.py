import cv2
import time
import numpy as np
import mediapipe as mp

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = {"upper": 13, "lower": 14, "left": 78, "right": 308}


def create_face_mesh(static_image_mode=False, max_num_faces=4):
    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode=static_image_mode,
        max_num_faces=max_num_faces,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )


def get_point(landmarks, index, width, height):
    p = landmarks[index]
    return np.array([p.x * width, p.y * height], dtype=np.float64)


def distance(p1, p2):
    return float(np.linalg.norm(p1 - p2))


def calculate_ear(landmarks, eye_indices, width, height):
    p = [get_point(landmarks, i, width, height) for i in eye_indices]
    v1 = distance(p[1], p[5])
    v2 = distance(p[2], p[4])
    horizontal = distance(p[0], p[3])
    if horizontal < 1e-6:
        return 0.0
    return (v1 + v2) / (2.0 * horizontal)


def calculate_mar(landmarks, width, height):
    upper = get_point(landmarks, MOUTH["upper"], width, height)
    lower = get_point(landmarks, MOUTH["lower"], width, height)
    left = get_point(landmarks, MOUTH["left"], width, height)
    right = get_point(landmarks, MOUTH["right"], width, height)
    mouth_width = distance(left, right)
    if mouth_width < 1e-6:
        return 0.0
    return distance(upper, lower) / mouth_width


def calculate_yaw(landmarks, width, height):
    indices = [1, 152, 33, 263, 61, 291]
    image_points = np.array(
        [get_point(landmarks, i, width, height) for i in indices],
        dtype=np.float64
    )

    model_points = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1)
    ], dtype=np.float64)

    focal_length = float(width)
    center = (width / 2.0, height / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    success, rotation_vector, _ = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        np.zeros((4, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_SQPNP
    )

    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles = cv2.RQDecomp3x3(rotation_matrix)[0]
    return float(angles[1])


def extract_face_features(image_bgr, face_mesh, timing=None):
    if image_bgr is None:
        return []

    height, width = image_bgr.shape[:2]
    if width < 20 or height < 20:
        return []

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    t0 = time.perf_counter()
    result = face_mesh.process(image_rgb)
    if timing is not None:
        item = timing.setdefault("FACEMESH", [0.0, 0])
        item[0] += (time.perf_counter() - t0) * 1000.0
        item[1] += 1

    if not result.multi_face_landmarks:
        return []

    all_features = []

    for face in result.multi_face_landmarks:
        landmarks = face.landmark

        t0 = time.perf_counter()
        left_ear = calculate_ear(landmarks, LEFT_EYE, width, height)
        right_ear = calculate_ear(landmarks, RIGHT_EYE, width, height)
        mar = calculate_mar(landmarks, width, height)

        xs = [p.x * width for p in landmarks]
        ys = [p.y * height for p in landmarks]

        if timing is not None:
            item = timing.setdefault("GEOMETRY", [0.0, 0])
            item[0] += (time.perf_counter() - t0) * 1000.0
            item[1] += 1

        t0 = time.perf_counter()
        yaw = calculate_yaw(landmarks, width, height)
        if timing is not None:
            item = timing.setdefault("SQPNP", [0.0, 0])
            item[0] += (time.perf_counter() - t0) * 1000.0
            item[1] += 1

        all_features.append({
            "ear": float((left_ear + right_ear) / 2.0),
            "mar": mar,
            "yaw_deg": yaw,
            "landmark_count": len(landmarks),
            "bbox": [
                max(0.0, min(xs)),
                max(0.0, min(ys)),
                min(float(width), max(xs)),
                min(float(height), max(ys))
            ]
        })

    return all_features
