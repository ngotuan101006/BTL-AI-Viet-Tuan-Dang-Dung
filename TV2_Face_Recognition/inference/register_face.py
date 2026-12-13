import os
import sys
import re
import json
import time
import ctypes
import cv2
import numpy as np
import tensorrt as trt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_DIR = os.path.join(ROOT, "05_MODELS", "buffalo_m")
DET_ENGINE = MODEL_DIR + "/det_2.5g_640_fp32.engine"
ARC_ENGINE = MODEL_DIR + "/w600k_r50_fp32.engine"

DATABASE_DIR = os.path.join(ROOT, "06_DATABASE")
CAMERA_DIR = os.path.join(ROOT, "07_RUNTIME", "camera")
sys.path.insert(0, CAMERA_DIR)
from rtsp_config import RTSP_URL

INPUT_SIZE = 640
CONF_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4
STRIDES = [8, 16, 32]

# Precompute SCRFD anchor centers once; input size and strides are fixed.
ANCHOR_CENTERS = {}
for _stride in STRIDES:
    _feature_size = INPUT_SIZE // _stride
    _grid = np.stack(np.mgrid[:_feature_size, :_feature_size][::-1], axis=-1).astype(np.float32)
    _centers = _grid.reshape(-1, 2) * _stride
    ANCHOR_CENTERS[_stride] = np.repeat(_centers, 2, axis=0)
SAMPLE_TARGET = 20
SAMPLE_INTERVAL = 1.5

TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041]
], dtype=np.float32)

cuda = ctypes.CDLL(
    "/usr/local/cuda-10.2/targets/aarch64-linux/lib/libcudart.so"
)

cuda.cudaMalloc.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t
]
cuda.cudaMalloc.restype = ctypes.c_int
cuda.cudaFree.argtypes = [ctypes.c_void_p]
cuda.cudaFree.restype = ctypes.c_int
cuda.cudaMemcpy.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_size_t, ctypes.c_int
]
cuda.cudaMemcpy.restype = ctypes.c_int


def check_cuda(result, operation):
    if result != 0:
        raise RuntimeError(
            "{} that bai, CUDA error {}".format(operation, result)
        )


def load_engine(path):
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    with open(path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    if engine is None:
        raise RuntimeError("Khong load duoc engine: " + path)

    context = engine.create_execution_context()

    if context is None:
        raise RuntimeError("Khong tao duoc execution context")

    return engine, context


def allocate_buffers(engine, context):
    bindings = [0] * engine.num_bindings
    memories = {}

    for i in range(engine.num_bindings):
        name = engine.get_binding_name(i)
        shape = tuple(context.get_binding_shape(i))
        dtype = trt.nptype(engine.get_binding_dtype(i))
        host = np.empty(shape, dtype=dtype)

        device = ctypes.c_void_p()
        check_cuda(
            cuda.cudaMalloc(ctypes.byref(device), host.nbytes),
            "cudaMalloc " + name
        )

        bindings[i] = device.value
        memories[name] = {
            "host": host,
            "device": device,
            "index": i,
            "input": engine.binding_is_input(i)
        }

    return bindings, memories


def release_buffers(memories):
    for info in memories.values():
        if info["device"]:
            cuda.cudaFree(info["device"])


def preprocess(frame):
    height, width = frame.shape[:2]
    scale = min(INPUT_SIZE / height, INPUT_SIZE / width)

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(frame, (new_width, new_height))

    canvas = np.zeros(
        (INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8
    )
    canvas[:new_height, :new_width] = resized

    image = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    image = (image.astype(np.float32) - 127.5) / 128.0
    image = np.transpose(image, (2, 0, 1))[None, ...]

    return np.ascontiguousarray(image, dtype=np.float32), scale


def detect_faces(frame, engine, context, bindings, memories):
    input_data, scale = preprocess(frame)

    info = memories["input.1"]
    check_cuda(
        cuda.cudaMemcpy(
            info["device"],
            input_data.ctypes.data_as(ctypes.c_void_p),
            input_data.nbytes,
            1
        ),
        "SCRFD input copy"
    )

    if not context.execute_v2(bindings):
        raise RuntimeError("SCRFD inference that bai")

    outputs = {}

    for name, info in memories.items():
        if info["input"]:
            continue

        host = info["host"]
        check_cuda(
            cuda.cudaMemcpy(
                ctypes.c_void_p(host.ctypes.data),
                info["device"],
                host.nbytes,
                2
            ),
            "SCRFD output copy " + name
        )
        outputs[name] = host

    return decode_outputs(outputs, frame.shape, scale)


def decode_outputs(outputs, frame_shape, scale):
    frame_height, frame_width = frame_shape[:2]
    all_boxes = []
    all_scores = []
    all_landmarks = []

    for stride in STRIDES:
        score_name = {8: "446", 16: "466", 32: "486"}[stride]
        bbox_name = {8: "449", 16: "469", 32: "489"}[stride]
        landmark_name = {8: "452", 16: "472", 32: "492"}[stride]

        scores = outputs[score_name].reshape(-1)
        bbox_preds = outputs[bbox_name].reshape(-1, 4)
        landmark_preds = outputs[landmark_name].reshape(-1, 10)

        centers = ANCHOR_CENTERS[stride]

        if len(scores) != len(centers):
            raise RuntimeError("SCRFD anchor/output mismatch")

        selected = np.where(scores >= CONF_THRESHOLD)[0]
        if len(selected) == 0:
            continue

        c = centers[selected]
        bp = bbox_preds[selected]
        lp = landmark_preds[selected]

        boxes = np.zeros_like(bp)
        boxes[:, 0] = c[:, 0] - bp[:, 0] * stride
        boxes[:, 1] = c[:, 1] - bp[:, 1] * stride
        boxes[:, 2] = c[:, 0] + bp[:, 2] * stride
        boxes[:, 3] = c[:, 1] + bp[:, 3] * stride

        points = lp.reshape(-1, 5, 2)
        points = c[:, None, :] + points * stride

        boxes /= scale
        points /= scale

        all_boxes.extend(boxes.tolist())
        all_scores.extend(scores[selected].tolist())
        all_landmarks.extend(points.tolist())

    if not all_boxes:
        return [], [], []

    boxes = np.array(all_boxes, dtype=np.float32)
    scores = np.array(all_scores, dtype=np.float32)
    landmarks = np.array(all_landmarks, dtype=np.float32)

    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    order = scores.argsort()[::-1]
    keep = []

    while len(order) > 0:
        current = order[0]
        keep.append(current)

        if len(order) == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])

        intersection = (
            np.maximum(0, xx2 - xx1) *
            np.maximum(0, yy2 - yy1)
        )
        union = areas[current] + areas[rest] - intersection
        iou = intersection / np.maximum(union, 1e-6)
        order = rest[iou <= NMS_THRESHOLD]

    boxes = boxes[keep]
    scores = scores[keep]
    landmarks = landmarks[keep]

    boxes[:, [0, 2]] = np.clip(
        boxes[:, [0, 2]], 0, frame_width - 1
    )
    boxes[:, [1, 3]] = np.clip(
        boxes[:, [1, 3]], 0, frame_height - 1
    )

    landmarks[:, :, 0] = np.clip(
        landmarks[:, :, 0], 0, frame_width - 1
    )
    landmarks[:, :, 1] = np.clip(
        landmarks[:, :, 1], 0, frame_height - 1
    )

    return boxes, scores, landmarks


def make_embedding(aligned, engine, context, bindings, memories):
    image = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
    image = (image.astype(np.float32) - 127.5) / 127.5
    input_data = np.transpose(image, (2, 0, 1))[None, ...]
    input_data = np.ascontiguousarray(input_data, dtype=np.float32)

    input_info = None
    output_info = None

    for info in memories.values():
        if info["input"]:
            input_info = info
        else:
            output_info = info

    if input_info is None or output_info is None:
        raise RuntimeError("ArcFace binding khong hop le")

    if tuple(input_data.shape) != tuple(input_info["host"].shape):
        raise RuntimeError("ArcFace input shape khong dung")

    check_cuda(
        cuda.cudaMemcpy(
            input_info["device"],
            input_data.ctypes.data_as(ctypes.c_void_p),
            input_data.nbytes,
            1
        ),
        "ArcFace input copy"
    )

    if not context.execute_v2(bindings):
        raise RuntimeError("ArcFace inference that bai")

    output = output_info["host"]
    check_cuda(
        cuda.cudaMemcpy(
            ctypes.c_void_p(output.ctypes.data),
            output_info["device"],
            output.nbytes,
            2
        ),
        "ArcFace output copy"
    )

    embedding = output.reshape(-1).copy()

    if embedding.size != 512:
        raise RuntimeError("Embedding khong co 512 chieu")

    if not np.all(np.isfinite(embedding)):
        raise RuntimeError("Embedding co NaN hoac Inf")

    norm = float(np.linalg.norm(embedding))
    if norm < 1e-12:
        raise RuntimeError("Embedding bang 0")

    return (embedding / norm).astype(np.float32)


def open_camera():
    """Mo camera RTSP, thu toi da 5 lan."""
    for attempt in range(1, 6):
        print("Dang mo camera, lan {}/5...".format(attempt))
        camera = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

        if camera.isOpened():
            print("CAMERA: CONNECTED")
            return camera

        camera.release()
        print("Mo camera that bai.")
        time.sleep(2)

    raise RuntimeError("Khong the ket noi camera RTSP sau 5 lan thu")


def main():
    print("===== FACE REGISTRATION =====")
    name = input("Nhap ten nguoi can dang ky: ").strip()

    if not name:
        raise RuntimeError("Ten khong duoc de trong")

    safe_name = re.sub(r"[^\w-]", "_", name, flags=re.UNICODE)
    if not safe_name:
        raise RuntimeError("Ten khong hop le")

    person_dir = os.path.join(DATABASE_DIR, safe_name)

    if os.path.exists(person_dir):
        raise RuntimeError(
            "Nguoi nay da co du lieu. Khong ghi de: " + person_dir
        )

    image_dir = person_dir + "/images"
    embedding_dir = person_dir + "/embeddings"

    os.makedirs(image_dir)
    os.makedirs(embedding_dir)

    print("\nDang nap SCRFD...")
    det_engine, det_context = load_engine(DET_ENGINE)
    det_bindings, det_memories = allocate_buffers(
        det_engine, det_context
    )
    print("SCRFD: SUCCESS")

    print("\nDang nap ArcFace...")
    arc_engine, arc_context = load_engine(ARC_ENGINE)
    arc_bindings, arc_memories = allocate_buffers(
        arc_engine, arc_context
    )
    print("ArcFace: SUCCESS")

    cap = None
    saved_scores = []
    saved_files = []

    try:
        print("\nDang ket noi camera...")
        cap = open_camera()
        print("\nNguoi can dang ky hay:")
        print("- Nhin thang camera luc bat dau.")
        print("- Sau do quay mat nhe sang trai/phai.")
        print("- Thay doi goc mat nhe, khong di khoi khung hinh.")
        input("\nNhan Enter de bat dau chup 20 mau...")

        count = 0
        last_sample_time = 0
        frame_count = 0
        consecutive_failures = 0
        reconnect_attempts = 0

        while count < SAMPLE_TARGET:
            ret, frame = cap.read()
            frame_count += 1

            if not ret:
                consecutive_failures += 1
                print(
                    "Doc frame that bai: {}/5".format(
                        consecutive_failures
                    )
                )

                if consecutive_failures >= 5:
                    reconnect_attempts += 1

                    if reconnect_attempts > 5:
                        raise RuntimeError(
                            "Camera mat ket noi qua nhieu lan"
                        )

                    print(
                        "\nMat luong RTSP. Dang ket noi lai "
                        "({}/5)...".format(reconnect_attempts)
                    )

                    cap.release()
                    time.sleep(2)
                    cap = open_camera()
                    consecutive_failures = 0

                else:
                    time.sleep(0.2)

                continue

            consecutive_failures = 0

            now = time.time()
            if now - last_sample_time < SAMPLE_INTERVAL:
                continue

            boxes, scores, landmarks = detect_faces(
                frame, det_engine, det_context,
                det_bindings, det_memories
            )

            if len(scores) == 0:
                if frame_count % 30 == 0:
                    print("Chua thay khuon mat...")
                continue

            # Chon khuon mat co dien tich lon nhat
            areas = [
                max(0, b[2] - b[0]) * max(0, b[3] - b[1])
                for b in boxes
            ]
            index = int(np.argmax(areas))
            box = boxes[index]
            score = float(scores[index])
            points = landmarks[index]

            face_width = float(box[2] - box[0])
            face_height = float(box[3] - box[1])

            if face_width < 50 or face_height < 50:
                print("Khuon mat qua nho, hay lai gan camera.")
                last_sample_time = now
                continue

            matrix, inliers = cv2.estimateAffinePartial2D(
                points.astype(np.float32), TEMPLATE
            )

            if matrix is None:
                print("Can chinh that bai, bo qua mau.")
                last_sample_time = now
                continue

            aligned = cv2.warpAffine(
                frame, matrix, (112, 112),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0)
            )

            embedding = make_embedding(
                aligned, arc_engine, arc_context,
                arc_bindings, arc_memories
            )

            count += 1
            image_path = image_dir + "/sample_{:03d}.jpg".format(count)
            embedding_path = (
                embedding_dir + "/sample_{:03d}.npy".format(count)
            )

            if not cv2.imwrite(image_path, aligned):
                count -= 1
                raise RuntimeError("Khong luu duoc anh: " + image_path)

            np.save(embedding_path, embedding)

            saved_scores.append(score)
            saved_files.append({
                "image": "images/sample_{:03d}.jpg".format(count),
                "embedding": "embeddings/sample_{:03d}.npy".format(count),
                "detection_confidence": score
            })

            last_sample_time = now
            print(
                "Da luu mau {:02d}/{:02d} | SCRFD confidence: {:.3f} | "
                "Embedding: 512".format(
                    count, SAMPLE_TARGET, score
                )
            )

        metadata = {
            "person_name": name,
            "person_id": safe_name,
            "sample_count": count,
            "embedding_dimensions": 512,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "samples": saved_files
        }

        with open(person_dir + "/metadata.json", "w") as f:
            json.dump(metadata, f, indent=4, ensure_ascii=False)

        print("\n===== REGISTRATION COMPLETE =====")
        print("Ten:", name)
        print("So mau:", count)
        print("Thu muc:", person_dir)
        print("Anh:", image_dir)
        print("Embedding:", embedding_dir)
        print("Metadata:", person_dir + "/metadata.json")

    except KeyboardInterrupt:
        print("\nDa dung chuong trinh theo yeu cau.")

    finally:
        if cap is not None:
            cap.release()

        release_buffers(det_memories)
        release_buffers(arc_memories)
        print("CAMERA RELEASED")
        print("GPU MEMORY RELEASED")


if __name__ == "__main__":
    main()
