import os

# Phai dat TRUOC khi import numpy/cv2.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import sys
import time
import threading
import queue
import glob
from collections import deque

import cv2
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
sys.path.insert(0, ROOT)
INFERENCE_DIR = os.path.join(CURRENT_DIR, "inference")
sys.path.insert(0, INFERENCE_DIR)
sys.path.insert(0, CURRENT_DIR)

import register_face as rf
from face_tracker_antispoof_v2 import FaceTracker
from optical_flow_tracker_v2 import OpticalFlowTrackerV2
from antispoof.m4_batch_worker_v2 import M4BatchWorkerV2
from antispoof.live_m4_temporal_v2 import M4TemporalAntiSpoof
from motor_gate import SafetyGate, NullMotor

DATABASE_DIR = os.path.join(ROOT, "06_DATABASE")

# Nguong nhan dien
MAX_THRESHOLD = 0.50
TOP5_THRESHOLD = 0.45
ARCFACE_RECHECK_INTERVAL = 1.0
SCRFD_INTERVAL = 6

# --- M4 lap lich ---
M4_MAX_PENDING_PER_TRACK = 3
M4_BURST_TIMEOUT_SEC = 2.6
M4_MAX_CONSECUTIVE_FAILS = 2
M4_BASE_VALIDITY_SEC = 3.8
M4_EXTRA_VALIDITY_PER_TRACK = 3.0
M4_MAX_VALIDITY_SEC = 8.5
MAX_M4_TRACKS = 4

SCRFD_MAX_STALE_FRAMES = 6

# --- Camera ---
CAMERA_STALE_SEC = 1.0
CAMERA_RECONNECT_AFTER_SEC = 3.0


def load_database():
    """Nap database va dong goi ma tran lien tuc de giam COMPARE xuong < 0.5 ms."""
    database = {}
    all_vecs = []
    person_slices = []

    for person_name in sorted(os.listdir(DATABASE_DIR)):
        person_dir = os.path.join(DATABASE_DIR, person_name)

        if not os.path.isdir(person_dir) or person_name.startswith("backup_"):
            continue

        embedding_dir = os.path.join(person_dir, "embeddings")
        if not os.path.isdir(embedding_dir):
            continue

        vectors = []
        for path in sorted(glob.glob(embedding_dir + "/*.npy")):
            embedding = np.load(path, allow_pickle=False)
            embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)

            if embedding.size != 512 or not np.all(np.isfinite(embedding)):
                continue

            norm = float(np.linalg.norm(embedding))
            if norm < 1e-12:
                continue

            vectors.append(embedding / norm)

        if vectors:
            stacked = np.stack(vectors)
            database[person_name] = stacked
            start_idx = len(all_vecs)
            all_vecs.extend(vectors)
            person_slices.append((person_name, start_idx, len(all_vecs)))

    if not database:
        raise RuntimeError("Database khong co embedding hop le")

    print("\n========== DATABASE ==========")
    for name, vectors in database.items():
        print("{}: {} embeddings".format(name, len(vectors)))

    return {
        "matrix": np.asarray(all_vecs, dtype=np.float32),
        "slices": person_slices
    }


def compare_embedding(query_embedding, packed_db):
    """Nhan ma tran 1 lan duy nhat + np.partition (< 0.5 ms)."""
    all_scores = np.dot(packed_db["matrix"], query_embedding)
    results = []

    for person_name, start_idx, end_idx in packed_db["slices"]:
        scores = all_scores[start_idx:end_idx]
        if scores.size > 5:
            top5_scores = np.partition(scores, -5)[-5:]
            maximum = float(np.max(top5_scores))
            top5_average = float(np.mean(top5_scores))
        else:
            maximum = float(np.max(scores))
            top5_average = float(np.mean(scores))

        results.append({
            "name": person_name,
            "max": maximum,
            "top5": top5_average
        })

    results.sort(key=lambda item: item["top5"], reverse=True)
    return results


def align_face(frame, landmarks):
    """Can chinh khuon mat theo dung template ArcFace luc dang ky."""
    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(landmarks, dtype=np.float32),
        rf.TEMPLATE
    )

    if matrix is None:
        return None

    return cv2.warpAffine(
        frame,
        matrix,
        (112, 112),
        borderValue=(0, 0, 0)
    )


def camera_reader_loop(camera, latest_frame, frame_lock, stop_event):
    last_error_report = time.time()
    error_count = 0
    reader_report_start = time.monotonic()
    reader_frame_count = 0
    last_good = time.monotonic()
    backoff = 1.0

    try:
        while not stop_event.is_set():
            ret, frame = camera.read()

            if not ret or frame is None:
                error_count += 1
                now = time.time()

                if now - last_error_report >= 5:
                    print(
                        "Camera reader: {} lan doc loi trong 5 giay gan nhat.".format(
                            error_count
                        )
                    )
                    error_count = 0
                    last_error_report = now

                if time.monotonic() - last_good > CAMERA_RECONNECT_AFTER_SEC:
                    print("CAMERA: MAT TIN HIEU, DANG KET NOI LAI", flush=True)
                    camera.release()
                    new_camera = None

                    while not stop_event.is_set() and new_camera is None:
                        new_camera = open_camera_once()

                        if new_camera is None:
                            stop_event.wait(backoff)
                            backoff = min(backoff * 2.0, 15.0)

                    if new_camera is None:
                        break

                    camera = new_camera
                    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    backoff = 1.0
                    last_good = time.monotonic()

                    with frame_lock:
                        latest_frame["epoch"] += 1
                        latest_frame["camera"] = camera

                    print("CAMERA: DA KET NOI LAI", flush=True)
                    continue

                time.sleep(0.05)
                continue

            last_good = time.monotonic()
            frame_timestamp = last_good

            with frame_lock:
                latest_frame["frame"] = frame
                latest_frame["timestamp"] = frame_timestamp
                latest_frame["seq"] += 1
                latest_frame["ring"].append((
                    latest_frame["seq"], frame, frame_timestamp
                ))

            reader_frame_count += 1
            reader_now = time.monotonic()
            reader_elapsed = reader_now - reader_report_start

            if reader_elapsed >= 2.0:
                reader_fps = reader_frame_count / reader_elapsed
                print(
                    "CAMERA READER | FPS: {:.2f} | Frames: {}".format(
                        reader_fps, reader_frame_count
                    ),
                    flush=True
                )
                reader_frame_count = 0
                reader_report_start = reader_now
    finally:
        try:
            camera.release()
        except Exception:
            pass


def get_top_m4_visible_ids(tracks_list, max_tracks=MAX_M4_TRACKS):
    """Chon toi da max_tracks khuon mat gan camera nhat (dien tich box lon nhat)."""
    visible = [t for t in tracks_list if t.missed == 0]
    if len(visible) <= max_tracks:
        return [t.track_id for t in visible]

    def box_area(t):
        b = getattr(t, "box", None)
        if not b or len(b) < 4:
            return 0.0
        return max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))

    visible.sort(key=box_area, reverse=True)
    return [t.track_id for t in visible[:max_tracks]]


def pick_active_track(sched, tracks_by_id, visible_ids,
                      anti_prediction_time, now):
    """Chon MOT track de M4 chay cong bang theo co che Fair Burst Round-Robin."""
    if not visible_ids:
        sched["active"] = None
        return None

    active = sched.get("active")

    if active in visible_ids:
        pred_time = anti_prediction_time.get(active)
        finished = pred_time is not None and pred_time > sched["since"]
        timed_out = now - sched["since"] > M4_BURST_TIMEOUT_SEC

        if not finished and not timed_out:
            return active

    def priority(track_id):
        pred_time = anti_prediction_time.get(track_id)
        return (
            -1.0 if pred_time is None else pred_time,
            track_id
        )

    pool = [tid for tid in visible_ids if tid != active] if len(visible_ids) > 1 else visible_ids
    best = min(pool, key=priority)
    sched["active"] = best
    sched["since"] = now
    return best


class TRTInferenceWorker:
    """
    Gop SCRFD + ArcFace vao 1 Worker nen duy nhat:
    - Main Loop khong bao gio phai doi GPU -> FPS dat ~15 FPS.
    - Cache ArcFace trong ARCFACE_RECHECK_INTERVAL cho ca UNKNOWN -> giam tranh GPU voi M4.
    """

    def __init__(self, packed_db, gpu_lock=None, max_pending=1):
        self.packed_db = packed_db
        self.gpu_lock = gpu_lock if gpu_lock is not None else threading.Lock()
        self.jobs = queue.Queue(maxsize=max_pending)
        self.results = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.error = None
        self.dropped_jobs = 0
        self.dropped_results = 0
        self._cached_identities = []
        self._diagnostic_saved = False

        self.thread = threading.Thread(
            target=self._run,
            name="TRTInferenceWorker",
            daemon=True
        )
        self.thread.start()

    def wait_ready(self, timeout=45.0):
        if not self.ready_event.wait(timeout):
            return False
        return self.error is None

    def submit(self, frame, frame_index, timestamp):
        if self.stop_event.is_set() or self.error is not None:
            return False

        job = {
            "frame": frame,
            "frame_index": int(frame_index),
            "timestamp": float(timestamp)
        }

        try:
            self.jobs.put_nowait(job)
            return True
        except queue.Full:
            try:
                self.jobs.get_nowait()
                self.jobs.task_done()
            except queue.Empty:
                pass

            self.dropped_jobs += 1
            try:
                self.jobs.put_nowait(job)
                return True
            except queue.Full:
                self.dropped_jobs += 1
                return False

    def get_result(self):
        latest = None
        while True:
            try:
                latest = self.results.get_nowait()
                self.results.task_done()
            except queue.Empty:
                break
        return latest

    def close(self, timeout=30.0):
        self.stop_event.set()
        self.thread.join(timeout=timeout)
        return not self.thread.is_alive()

    @staticmethod
    def _box_iou(a, b):
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    def _run(self):
        det_memories = None
        arc_memories = None
        try:
            with self.gpu_lock:
                det_engine, det_context = rf.load_engine(rf.DET_ENGINE)
                det_bindings, det_memories = rf.allocate_buffers(
                    det_engine, det_context
                )
                arc_engine, arc_context = rf.load_engine(rf.ARC_ENGINE)
                arc_bindings, arc_memories = rf.allocate_buffers(
                    arc_engine, arc_context
                )
            self.ready_event.set()

            while not self.stop_event.is_set():
                try:
                    job = self.jobs.get(timeout=0.1)
                except queue.Empty:
                    continue

                try:
                    started = time.perf_counter()
                    with self.gpu_lock:
                        boxes, scores, landmarks = rf.detect_faces(
                            job["frame"],
                            det_engine,
                            det_context,
                            det_bindings,
                            det_memories
                        )
                    scrfd_ms = (time.perf_counter() - started) * 1000.0

                    now = time.monotonic()
                    detections = []
                    new_cache = []
                    align_ms_total = 0.0
                    align_calls = 0
                    arc_ms_total = 0.0
                    arc_calls = 0
                    cmp_ms_total = 0.0
                    cmp_calls = 0

                    for index in range(len(scores)):
                        box = boxes[index].tolist()
                        face_width = box[2] - box[0]
                        face_height = box[3] - box[1]
                        if face_width < 32 or face_height < 32:
                            continue

                        matched_cache = None
                        for item in self._cached_identities:
                            if (
                                now - item["time"] < ARCFACE_RECHECK_INTERVAL
                                and self._box_iou(item["box"], box) >= 0.72
                            ):
                                matched_cache = item
                                break

                        if matched_cache is not None:
                            detections.append({
                                "box": box,
                                "candidate": None,
                                "embedding": None
                            })
                            new_cache.append({
                                "box": box,
                                "candidate": matched_cache["candidate"],
                                "time": matched_cache["time"]
                            })
                            continue

                        t_al = time.perf_counter()
                        aligned = align_face(job["frame"], landmarks[index])
                        align_ms_total += (time.perf_counter() - t_al) * 1000.0
                        align_calls += 1

                        if aligned is None:
                            continue

                        if not self._diagnostic_saved:
                            x1, y1, x2, y2 = [int(v) for v in box]
                            pad_x = int(face_width * 0.20)
                            pad_y = int(face_height * 0.20)
                            cx1 = max(0, x1 - pad_x)
                            cy1 = max(0, y1 - pad_y)
                            cx2 = min(job["frame"].shape[1], x2 + pad_x)
                            cy2 = min(job["frame"].shape[0], y2 + pad_y)
                            face_crop = job["frame"][cy1:cy2, cx1:cx2]

                            cv2.imwrite(
                                os.path.join(INFERENCE_DIR, "recognize_source.jpg"),
                                job["frame"]
                            )
                            cv2.imwrite(
                                os.path.join(INFERENCE_DIR, "recognize_face_crop.jpg"),
                                face_crop
                            )
                            cv2.imwrite(
                                os.path.join(INFERENCE_DIR, "recognize_aligned.jpg"),
                                aligned
                            )
                            self._diagnostic_saved = True
                            print("DA LUU 3 ANH KIEM TRA CAN CHINH.", flush=True)

                        t_arc = time.perf_counter()
                        with self.gpu_lock:
                            embedding = rf.make_embedding(
                                aligned,
                                arc_engine,
                                arc_context,
                                arc_bindings,
                                arc_memories
                            )
                        arc_ms_total += (time.perf_counter() - t_arc) * 1000.0
                        arc_calls += 1

                        t_cmp = time.perf_counter()
                        results = compare_embedding(embedding, self.packed_db)
                        cmp_ms_total += (time.perf_counter() - t_cmp) * 1000.0
                        cmp_calls += 1

                        best = results[0]
                        if (
                            best["max"] >= MAX_THRESHOLD
                            and best["top5"] >= TOP5_THRESHOLD
                        ):
                            candidate = best["name"]
                        else:
                            candidate = "UNKNOWN"

                        detections.append({
                            "box": box,
                            "candidate": candidate,
                            "embedding": embedding.copy()
                        })
                        new_cache.append({
                            "box": box,
                            "candidate": candidate,
                            "time": now
                        })

                    self._cached_identities = new_cache

                    result = {
                        "frame": job["frame"],
                        "frame_index": job["frame_index"],
                        "timestamp": job["timestamp"],
                        "detections": detections,
                        "scrfd_ms": scrfd_ms,
                        "align_ms": (align_ms_total, align_calls),
                        "arc_ms": (arc_ms_total, arc_calls),
                        "cmp_ms": (cmp_ms_total, cmp_calls)
                    }

                    try:
                        self.results.put_nowait(result)
                    except queue.Full:
                        try:
                            self.results.get_nowait()
                            self.results.task_done()
                            self.dropped_results += 1
                        except queue.Empty:
                            pass
                        try:
                            self.results.put_nowait(result)
                        except queue.Full:
                            self.dropped_results += 1
                finally:
                    self.jobs.task_done()

        except Exception as exc:
            self.error = repr(exc)
            self.ready_event.set()
        finally:
            with self.gpu_lock:
                if arc_memories is not None:
                    try:
                        rf.release_buffers(arc_memories)
                    except Exception as exc:
                        print("ARCFACE BUFFER RELEASE ERROR:", repr(exc))
                if det_memories is not None:
                    try:
                        rf.release_buffers(det_memories)
                    except Exception as exc:
                        print("SCRFD BUFFER RELEASE ERROR:", repr(exc))


def open_camera_once():
    camera = cv2.VideoCapture(
        rf.RTSP_URL,
        cv2.CAP_FFMPEG,
        [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000
        ]
    )

    if camera.isOpened():
        return camera

    camera.release()
    return None


def open_camera_with_timeout():
    for attempt in range(1, 6):
        print("Dang mo camera RTSP, lan {}/5...".format(attempt))
        camera = open_camera_once()

        if camera is not None:
            print("CAMERA: CONNECTED (OPEN TIMEOUT 5000ms, READ TIMEOUT 3000ms)")
            return camera

        print("Mo camera that bai.")
        time.sleep(2)

    raise RuntimeError("Khong the ket noi camera RTSP sau 5 lan thu")


def main():
    gpu_lock = threading.Lock()
    trt_worker = None
    camera = None
    m4_worker = None
    m4_temporal = None
    m4_pending_tracks = {}
    m4_missing_tracks = set()
    m4_reset_after_seq = {}
    m4_track_epoch = {}
    last_sample_time = {}
    sample_frame_index = {}
    anti_status = {}
    anti_prediction_time = {}
    m4_extract_stats = {}
    m4_last_submit_seq = {}
    m4_fail_streak = {}
    m4_sched = {"active": None, "since": 0.0}
    m4_funnel = {}
    motor = None
    gate = None
    camera_stale = False
    last_cam_epoch = 0

    try:
        print("========== LOAD DATABASE ==========")
        packed_db = load_database()

        print("\n========== START TRT INFERENCE WORKER ==========")
        trt_worker = TRTInferenceWorker(
            packed_db=packed_db,
            gpu_lock=gpu_lock,
            max_pending=1
        )
        if not trt_worker.wait_ready(45.0):
            raise RuntimeError(
                "TRT WORKER INIT FAILED: {}".format(trt_worker.error)
            )
        print("TRT WORKER (SCRFD + ARCFACE): READY")

        print("\n========== LOAD M4 ANTISPOOF ==========")
        m4_temporal = M4TemporalAntiSpoof()
        m4_worker = M4BatchWorkerV2(gpu_lock=threading.Lock())

        if not m4_worker.wait_ready(45):
            raise RuntimeError(
                "M4 WORKER INIT FAILED: {}".format(m4_worker.error)
            )

        print("M4 BATCH WORKER: READY")
        print("M4 TEMPORAL MODEL: READY")

        print("\n========== CONNECT CAMERA ==========")
        camera = open_camera_with_timeout()
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        latest_frame = {
            "frame": None, "seq": 0, "timestamp": None,
            "epoch": 0, "camera": camera,
            "ring": deque(maxlen=4)
        }
        frame_lock = threading.Lock()
        camera_stop = threading.Event()

        camera_thread = threading.Thread(
            target=camera_reader_loop,
            args=(camera, latest_frame, frame_lock, camera_stop),
            daemon=True
        )
        camera_thread.start()

        print("Da khoi dong luong doc camera rieng.")

        motor = NullMotor()
        gate = SafetyGate(
            min_real_streak=2,
            cooldown_sec=5.0,
            block_on_any_spoof=True,
            block_if_unknown_present=False
        )

        print("\nBAT DAU NHAN DIEN. Nhan Ctrl+C de dung.\n")

        processed_frames = 0
        stage_stats = {
            "SCRFD": [0.0, 0],
            "ALIGN": [0.0, 0],
            "ARCFACE": [0.0, 0],
            "COMPARE": [0.0, 0],
            "LOOP": [0.0, 0],
            "M4_BATCH": [0.0, 0],
            "CROP": [0.0, 0],
            "FACEMESH": [0.0, 0],
            "GEOMETRY": [0.0, 0],
            "SQPNP": [0.0, 0],
            "QUALITY": [0.0, 0],
            "TOTAL": [0.0, 0],
            "TEMPORAL": [0.0, 0]
        }
        fps_window_start = time.monotonic()
        fps_value = 0.0
        last_report = time.time()
        last_frame_seq = 0
        camera_seq_skipped_total = 0
        camera_seq_delta_max = 0
        tracker = FaceTracker(
            iou_threshold=0.15,
            max_missed=45,
            max_history=6
        )
        flow_tracker = OpticalFlowTrackerV2()

        def reset_all_state():
            tracker.tracks.clear()
            flow_tracker.clear()
            m4_temporal.close()
            for key in list(m4_track_epoch):
                m4_track_epoch[key] += 1
                m4_reset_after_seq[key] = last_frame_seq
            for container in (
                m4_pending_tracks, last_sample_time, sample_frame_index,
                anti_status, anti_prediction_time,
                m4_extract_stats, m4_last_submit_seq, m4_fail_streak
            ):
                container.clear()
            m4_missing_tracks.clear()
            m4_sched["active"] = None
            gate.reset()

        def submit_m4_candidates(tracks_list, cands, src_frame, src_seq, src_ts):
            eligible = []
            sched_now = time.monotonic()
            tracks_by_id = {t.track_id: t for t in tracks_list}
            visible_ids = get_top_m4_visible_ids(tracks_list, MAX_M4_TRACKS)
            active_track = pick_active_track(
                m4_sched, tracks_by_id, visible_ids,
                anti_prediction_time, sched_now
            )

            for detection, track_id in cands:
                m4_funnel["candidates"] = m4_funnel.get("candidates", 0) + 1

                if track_id != active_track:
                    m4_funnel["skip_not_active"] = (
                        m4_funnel.get("skip_not_active", 0) + 1
                    )
                    continue

                if (
                    len(m4_pending_tracks.get(track_id, ()))
                    >= M4_MAX_PENDING_PER_TRACK
                ):
                    m4_funnel["skip_pending"] = (
                        m4_funnel.get("skip_pending", 0) + 1
                    )
                    continue

                last_seq = m4_last_submit_seq.get(track_id)
                if last_seq is not None and src_seq <= last_seq:
                    m4_funnel["skip_same_frame"] = (
                        m4_funnel.get("skip_same_frame", 0) + 1
                    )
                    continue

                m4_extract_stats.setdefault(
                    track_id,
                    {
                        "attempts": 0,
                        "success": 0,
                        "failures": 0,
                        "total_extract_ms": 0.0,
                        "last_extract_ms": 0.0,
                        "predictions": 0,
                        "errors": 0,
                        "last_error": "NONE"
                    }
                )
                eligible.append((
                    track_id,
                    detection["box"],
                    m4_track_epoch.get(track_id, 0)
                ))

            if eligible:
                submitted = m4_worker.submit(
                    src_frame,
                    eligible,
                    src_seq,
                    src_ts
                )

                if submitted:
                    m4_funnel["submitted"] = (
                        m4_funnel.get("submitted", 0) + len(eligible)
                    )
                    for track_id, box, epoch in eligible:
                        m4_pending_tracks.setdefault(track_id, set()).add(src_seq)
                        m4_last_submit_seq[track_id] = src_seq
                        m4_extract_stats[track_id]["attempts"] += 1
                else:
                    m4_funnel["queue_full"] = (
                        m4_funnel.get("queue_full", 0) + len(eligible)
                    )

        from command_map import LogSink
        from auth_manager import AuthManager
        from gesture_system import GestureWorker, CommandDispatcher
        from recognizer_v5 import AirLetterRecognizer

        auth_mgr = AuthManager()
        letter_rec = AirLetterRecognizer("airletters_hybrid_v5_4d.onnx", conf_thresh=0.65)
        cmd_disp = CommandDispatcher(letter_rec, auth_mgr, LogSink())
        gesture_worker = GestureWorker(auth_mgr, cmd_disp, max_hands=2)
        gesture_worker.start()

        from web_preview import WebPreviewServer
        web_preview = WebPreviewServer(host="0.0.0.0", port=5000)
        web_preview.start()

        scrfd_frame_counter = 0
        flow_diag_success = 0
        flow_diag_fail = 0
        flow_diag_candidates = 0
        detections = []
        draw_lock_until = 0.0
        locked_gesture_boxes = {}

        while True:
            with frame_lock:
                current_seq = latest_frame["seq"]

                if current_seq != last_frame_seq:
                    seq_delta = current_seq - last_frame_seq
                    if seq_delta > 1:
                        camera_seq_skipped_total += seq_delta - 1
                    camera_seq_delta_max = max(camera_seq_delta_max, seq_delta)

                    frame = latest_frame["frame"]
                    frame_timestamp = latest_frame["timestamp"]

                    backlog = []
                    if 0 < last_frame_seq and 1 < seq_delta <= 4:
                        backlog = [
                            item for item in latest_frame["ring"]
                            if last_frame_seq < item[0] < current_seq
                        ]

                    last_frame_seq = current_seq
                else:
                    frame = None
                    frame_timestamp = None
                    backlog = []

            if frame is None:
                with frame_lock:
                    last_ts = latest_frame["timestamp"]

                if (
                    last_ts is not None
                    and time.monotonic() - last_ts > CAMERA_STALE_SEC
                    and not camera_stale
                ):
                    camera_stale = True
                    print("CAMERA STALE: KHOA MOTOR, XOA TRANG THAI", flush=True)
                    motor.safe_off()
                    reset_all_state()

                time.sleep(0.005)
                continue

            camera_stale = False

            now_draw = time.monotonic()
            if now_draw < draw_lock_until and locked_gesture_boxes:
                fh_c, fw_c = frame.shape[:2]
                face_still_there = False
                patches = locals().get("locked_face_patches", {})
                for tid, b in locked_gesture_boxes.items():
                    tpl = patches.get(tid)
                    if tpl is None:
                        face_still_there = True
                        break
                    # Mo rong vung tim kiem them 35% quanh vi tri cu de cho phep nguoi ve nghieng/nhich nhe
                    bw, bh = b[2] - b[0], b[3] - b[1]
                    sx1 = max(0, int(b[0] - 0.35 * bw))
                    sy1 = max(0, int(b[1] - 0.35 * bh))
                    sx2 = min(fw_c, int(b[2] + 0.35 * bw))
                    sy2 = min(fh_c, int(b[3] + 0.35 * bh))
                    if sx2 > sx1 + 32 and sy2 > sy1 + 32:
                        roi_gray = cv2.cvtColor(frame[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2GRAY)
                        # Scale roi ve ty le tuong ung voi patch 32x32
                        rw = max(32, int((sx2 - sx1) * 32.0 / max(1.0, bw)))
                        rh = max(32, int((sy2 - sy1) * 32.0 / max(1.0, bh)))
                        roi_small = cv2.resize(roi_gray, (rw, rh), interpolation=cv2.INTER_AREA)
                        res = cv2.matchTemplate(roi_small, tpl, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, _ = cv2.minMaxLoc(res)
                        if max_val >= 0.48:
                            face_still_there = True
                            break
                if not face_still_there:
                    draw_lock_until = 0.0
                    locked_gesture_boxes = {}

            if getattr(gesture_worker, "_stroke_finished_event", False):
                gesture_worker._stroke_finished_event = False
                draw_lock_until = 0.0
            elif getattr(gesture_worker, "_is_actively_drawing", False):
                draw_lock_until = now_draw + 2.5

            if now_draw < draw_lock_until and locked_gesture_boxes:
                fh_orig, fw_orig = frame.shape[:2]
                scale_x, scale_y = 256.0 / fw_orig, 144.0 / fh_orig
                scaled_boxes = {
                    tid: (b[0] * scale_x, b[1] * scale_y, b[2] * scale_x, b[3] * scale_y)
                    for tid, b in locked_gesture_boxes.items()
                }
                small_hand = cv2.resize(frame, (256, 144), interpolation=cv2.INTER_LINEAR)
                gesture_worker.submit(small_hand, scaled_boxes, now_draw)

                vis = cv2.flip(frame, 1)
                fh_vis, fw_vis = vis.shape[:2]
                for tid, b in locked_gesture_boxes.items():
                    rx1, y1, rx2, y2 = [int(v) for v in b]
                    x1, x2 = fw_vis - rx2, fw_vis - rx1
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                gesture_worker.draw_overlay(vis)
                rem_sec = max(0.0, draw_lock_until - now_draw)
                mode_lbl = "ACTIVE DRAWING (15 FPS LOCK)" if getattr(gesture_worker, "_is_actively_drawing", False) else "READY WINDOW: {:.1f}s".format(rem_sec)
                cv2.putText(
                    vis,
                    mode_lbl,
                    (15, fh_vis - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                web_preview.update_frame(cv2.resize(vis, (640, 360), interpolation=cv2.INTER_LINEAR))
                fps_window_start = time.monotonic()
                continue

            with frame_lock:
                cam_epoch_now = latest_frame["epoch"]

            if cam_epoch_now != last_cam_epoch:
                last_cam_epoch = cam_epoch_now
                print("CAMERA EPOCH DOI: XOA TRANG THAI", flush=True)
                motor.safe_off()
                reset_all_state()

            loop_t0 = time.perf_counter()
            processed_frames += 1

            # Chay bu cac frame bi lo bang OpticalFlowTrackerV2 (chi tinh cho track active)
            if backlog:
                catchup_tracks = list(tracker.tracks.values())
                active_catchup_id = m4_sched.get("active")
                for back_seq, back_frame, back_ts in backlog:
                    back_cands = []
                    for catchup_track in catchup_tracks:
                        if catchup_track.missed != 0:
                            continue
                        if active_catchup_id is not None and catchup_track.track_id != active_catchup_id:
                            continue
                        back_flow = flow_tracker.update(
                            catchup_track.track_id, back_frame
                        )
                        if back_flow is not None:
                            back_cands.append((
                                {'box': back_flow['box']},
                                catchup_track.track_id
                            ))
                    m4_funnel["catchup_frames"] = (
                        m4_funnel.get("catchup_frames", 0) + 1
                    )
                    submit_m4_candidates(
                        catchup_tracks, back_cands,
                        back_frame, back_seq, back_ts
                    )

            scrfd_frame_counter += 1
            if (scrfd_frame_counter - 1) % SCRFD_INTERVAL == 0:
                trt_worker.submit(frame, current_seq, frame_timestamp)

            trt_result = trt_worker.get_result()
            if trt_worker.error is not None:
                raise RuntimeError(
                    "TRT WORKER FAILED: {}".format(trt_worker.error)
                )
            run_trt = trt_result is not None
            m4_source_frame = frame
            m4_source_seq = current_seq
            m4_source_timestamp = frame_timestamp

            if run_trt:
                scrfd_seq = scrfd_result_seq = trt_result["frame_index"]
                scrfd_frame = trt_result["frame"]
                detections = trt_result["detections"]

                stage_stats["SCRFD"][0] += trt_result["scrfd_ms"]
                stage_stats["SCRFD"][1] += 1
                stage_stats["ALIGN"][0] += trt_result["align_ms"][0]
                stage_stats["ALIGN"][1] += trt_result["align_ms"][1]
                stage_stats["ARCFACE"][0] += trt_result["arc_ms"][0]
                stage_stats["ARCFACE"][1] += trt_result["arc_ms"][1]
                stage_stats["COMPARE"][0] += trt_result["cmp_ms"][0]
                stage_stats["COMPARE"][1] += trt_result["cmp_ms"][1]

                if current_seq - scrfd_seq > SCRFD_MAX_STALE_FRAMES:
                    run_trt = False

            if run_trt:
                tracks, detection_to_track_id, expired_track_ids = (
                    tracker.update_with_matches(detections)
                )

                m4_temporal.remove_expired(expired_track_ids)
                for expired_id in expired_track_ids:
                    m4_track_epoch[expired_id] = (
                        m4_track_epoch.get(expired_id, 0) + 1
                    )
                    m4_reset_after_seq[expired_id] = current_seq
                    m4_pending_tracks.pop(expired_id, None)
                    m4_missing_tracks.discard(expired_id)
                    flow_tracker.remove(expired_id)
                    last_sample_time.pop(expired_id, None)
                    sample_frame_index.pop(expired_id, None)
                    anti_status.pop(expired_id, None)
                    anti_prediction_time.pop(expired_id, None)
                    m4_extract_stats.pop(expired_id, None)
                    m4_worker.release_track(expired_id)

                m4_candidates = []
                for detection_index, detection in enumerate(detections):
                    track_id = detection_to_track_id.get(detection_index)
                    if track_id is not None:
                        if flow_tracker.anchor(
                            track_id, scrfd_frame, detection['box']
                        ):
                            if scrfd_seq != current_seq:
                                flow_result = flow_tracker.update(
                                    track_id, frame
                                )
                                if flow_result is not None:
                                    m4_candidates.append((
                                        {'box': flow_result['box']},
                                        track_id
                                    ))
                            else:
                                m4_candidates.append((detection, track_id))
            else:
                tracks = list(tracker.tracks.values())
                detection_to_track_id = {}
                expired_track_ids = []
                m4_candidates = []
                active_flow_id = m4_sched.get("active")
                for track in tracks:
                    if track.missed != 0:
                        continue
                    if active_flow_id is not None and track.track_id != active_flow_id:
                        continue
                    flow_result = flow_tracker.update(track.track_id, frame)
                    if flow_result is not None:
                        flow_diag_success += 1
                        track.box = flow_result['box']
                        m4_candidates.append((
                            {'box': flow_result['box']}, track.track_id
                        ))
                    else:
                        flow_diag_fail += 1

            worker_results = m4_worker.get_results()

            for worker_result in worker_results:
                result_frame = worker_result["frame_index"]
                result_timestamp = worker_result["timestamp"]
                track_ids = worker_result["track_ids"]
                result_epochs = worker_result["epochs"]
                samples = worker_result["samples"]

                elapsed_ms = worker_result.get("elapsed_ms", 0.0)
                stage_stats["M4_BATCH"][0] += elapsed_ms
                stage_stats["M4_BATCH"][1] += 1

                stage_stats["CROP"][0] += worker_result.get("crop_ms", 0.0)
                stage_stats["CROP"][1] += 1

                for name, values in worker_result.get("timing", {}).items():
                    if name in stage_stats:
                        stage_stats[name][0] += values[0]
                        stage_stats[name][1] += values[1]

                per_face_ms = elapsed_ms / float(max(1, len(track_ids)))

                for local_index, track_id in enumerate(track_ids):
                    pending_frames = m4_pending_tracks.get(track_id)
                    if pending_frames is not None:
                        pending_frames.discard(result_frame)
                        if not pending_frames:
                            m4_pending_tracks.pop(track_id, None)

                    if result_epochs[local_index] != m4_track_epoch.get(track_id, 0):
                        continue

                    track = tracker.tracks.get(track_id)
                    if track is None or track.missed != 0:
                        continue

                    if result_frame <= m4_reset_after_seq.get(track_id, -1):
                        continue

                    stats = m4_extract_stats.get(track_id)
                    if stats is None:
                        continue

                    stats["last_extract_ms"] = per_face_ms
                    stats["total_extract_ms"] += per_face_ms

                    m4_sample = samples.get(local_index)

                    if m4_sample is None:
                        stats["failures"] += 1
                        fail_streak = m4_fail_streak.get(track_id, 0) + 1
                        m4_fail_streak[track_id] = fail_streak

                        if fail_streak < M4_MAX_CONSECUTIVE_FAILS:
                            continue

                        m4_fail_streak[track_id] = 0
                        m4_temporal.reset_track(track_id)
                        m4_track_epoch[track_id] = (
                            m4_track_epoch.get(track_id, 0) + 1
                        )
                        m4_reset_after_seq[track_id] = result_frame
                        anti_status.pop(track_id, None)
                        anti_prediction_time.pop(track_id, None)
                        sample_frame_index.pop(track_id, None)
                        last_sample_time[track_id] = result_timestamp
                        continue

                    stats["success"] += 1
                    m4_fail_streak[track_id] = 0

                    t0 = time.perf_counter()
                    result = m4_temporal.add_sample(
                        track_id,
                        m4_sample,
                        result_frame,
                        result_timestamp
                    )
                    stage_stats["TEMPORAL"][0] += (
                        time.perf_counter() - t0
                    ) * 1000.0
                    stage_stats["TEMPORAL"][1] += 1

                    sample_frame_index[track_id] = result_frame
                    last_sample_time[track_id] = result_timestamp

                    if result is None:
                        m4_temporal.reset_track(track_id)
                        m4_track_epoch[track_id] = (
                            m4_track_epoch.get(track_id, 0) + 1
                        )
                        m4_reset_after_seq[track_id] = result_frame
                        sample_frame_index.pop(track_id, None)

                    else:
                        label = result.get("label")

                        if label in ("REAL", "SPOOF"):
                            anti_status[track_id] = result

                            if result.get("fresh_prediction") is True:
                                anti_prediction_time[track_id] = result_timestamp
                                stats["predictions"] += 1

                        elif label == "ERROR":
                            stats["errors"] += 1
                            stats["last_error"] = result.get(
                                "error", "UNKNOWN"
                            )

                        else:
                            prev_label = anti_status.get(track_id, {}).get("label")
                            if prev_label not in ("REAL", "SPOOF"):
                                anti_status[track_id] = result

            flow_diag_candidates += len(m4_candidates)

            submit_m4_candidates(
                tracks, m4_candidates,
                m4_source_frame, m4_source_seq, m4_source_timestamp
            )

            freshness_now = time.monotonic()
            active_pool_count = len(get_top_m4_visible_ids(tracks, MAX_M4_TRACKS))
            anti_validity = min(
                M4_MAX_VALIDITY_SEC,
                M4_BASE_VALIDITY_SEC + M4_EXTRA_VALIDITY_PER_TRACK * max(0, active_pool_count - 1)
            )

            for track in tracks:
                track_id = track.track_id

                if track.missed != 0:
                    if track.missed >= 15 and track_id not in m4_missing_tracks:
                        m4_missing_tracks.add(track_id)
                        m4_track_epoch[track_id] = (
                            m4_track_epoch.get(track_id, 0) + 1
                        )
                        m4_pending_tracks.pop(track_id, None)

                        sample_frame_index.pop(track_id, None)
                        anti_status.pop(track_id, None)
                        anti_prediction_time.pop(track_id, None)
                    continue

                m4_missing_tracks.discard(track_id)

                prediction_time = anti_prediction_time.get(track_id)

                if (
                    prediction_time is not None
                    and freshness_now - prediction_time > anti_validity
                ):
                    # Fail-closed: thu hoi nhan het han nhung GIU buffer de cap nhat nhanh khi toi luot
                    anti_status.pop(track_id, None)
                    anti_prediction_time.pop(track_id, None)

            gate_infos = [
                {
                    "track_id": t.track_id,
                    "name": t.confirmed_name,
                    "label": anti_status.get(t.track_id, {}).get("label"),
                    "prediction_time": anti_prediction_time.get(t.track_id)
                }
                for t in tracks if t.missed == 0
            ]
            gesture_now = time.monotonic()
            gesture_infos = [
                {
                    "track_id": t.track_id,
                    "name": t.confirmed_name,
                    "label": anti_status.get(t.track_id, {}).get("label"),
                    "occluded": False,
                }
                for t in tracks if t.missed == 0
            ]
            gesture_boxes = {
                t.track_id: t.box
                for t in tracks if t.missed == 0 and getattr(t, "box", None) is not None
            }
            auth_mgr.update(gesture_now, gesture_infos)
            active_auth_boxes = {
                tid: box for tid, box in gesture_boxes.items() if auth_mgr.is_authorized(tid)
            }
            if active_auth_boxes:
                locked_gesture_boxes = dict(active_auth_boxes)
                locked_face_patches = {}
                fh_p, fw_p = frame.shape[:2]
                for tid, b in active_auth_boxes.items():
                    x1, y1, x2, y2 = max(0, int(b[0])), max(0, int(b[1])), min(fw_p, int(b[2])), min(fh_p, int(b[3]))
                    if x2 > x1 + 10 and y2 > y1 + 10:
                        crop_gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                        locked_face_patches[tid] = cv2.resize(crop_gray, (32, 32), interpolation=cv2.INTER_AREA)
                draw_lock_until = time.monotonic() + 2.5
            pass

            decision = gate.evaluate(
                freshness_now, gate_infos, anti_validity
            )
            if decision.trigger:
                motor.trigger(decision.name)

            vis = cv2.flip(frame, 1)
            fh_vis, fw_vis = vis.shape[:2]
            for t in tracks:
                if t.missed != 0 or getattr(t, "box", None) is None:
                    continue
                rx1, y1, rx2, y2 = [int(v) for v in t.box]
                x1, x2 = fw_vis - rx2, fw_vis - rx1
                lbl = anti_status.get(t.track_id, {}).get("label", "WAIT")
                is_auth = auth_mgr.is_authorized(t.track_id)
                color = (0, 255, 0) if is_auth else ((0, 0, 255) if lbl == "SPOOF" else (0, 200, 255))
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                tag = f"ID:{t.track_id} {t.confirmed_name} [{lbl}]" + (" *AUTH*" if is_auth else "")
                cv2.putText(vis, tag, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)




            gesture_worker.draw_overlay(vis)
            web_preview.update_frame(vis)

            stage_stats["LOOP"][0] += (time.perf_counter() - loop_t0) * 1000.0
            stage_stats["LOOP"][1] += 1

            now = time.time()

            if now - last_report >= 2:
                fps_elapsed = time.monotonic() - fps_window_start
                fps_value = (
                    processed_frames / fps_elapsed
                    if fps_elapsed > 0 else 0.0
                )
                processed_frames = 0
                fps_window_start = time.monotonic()

                print("========== MULTIFACE | FPS: {:.2f} ==========".format(
                    fps_value
                ))

                with frame_lock:
                    camera_read_seq = latest_frame['seq']
                main_frames_window = int(round(fps_value * fps_elapsed))
                print(
                    '  CAMERA FLOW | Read seq: {} | Main frames: {} | '
                    'Skipped total: {} | Max seq delta: {}'.format(
                        camera_read_seq, main_frames_window,
                        camera_seq_skipped_total, camera_seq_delta_max
                    )
                )
                print(
                    '  WORKER QUEUE | M4 dropped jobs: {} | M4 dropped results: {} | '
                    'TRT dropped jobs: {} | TRT dropped results: {}'.format(
                        m4_worker.dropped_jobs, m4_worker.dropped_results,
                        trt_worker.dropped_jobs, trt_worker.dropped_results
                    )
                )
                print(
                    '  FLOW STATS | Success: {} | Fail: {} | Candidates: {}'.format(
                        flow_diag_success, flow_diag_fail,
                        flow_diag_candidates
                    )
                )
                print(
                    '  M4 FUNNEL | ' + ' | '.join(
                        '{}: {}'.format(k, m4_funnel.get(k, 0))
                        for k in (
                            'candidates', 'skip_not_active', 'skip_pending',
                            'skip_same_frame', 'submitted', 'queue_full',
                            'catchup_frames'
                        )
                    ) + ' | Active: {}'.format(m4_sched['active'])
                )
                m4_funnel.clear()
                flow_diag_success = 0
                flow_diag_fail = 0
                flow_diag_candidates = 0
                for name, values in stage_stats.items():
                    avg = values[0] / values[1] if values[1] else 0.0
                    print("  TIMING | {}: {:.1f} ms | Calls: {}".format(
                        name, avg, values[1]
                    ))
                    values[0] = 0.0
                    values[1] = 0

                for track in tracks:
                    if track.missed == 0:
                        current_candidate = (
                            track.history[-1]
                            if track.history
                            else "UNKNOWN"
                        )

                        anti = anti_status.get(track.track_id, {})
                        print(
                            "ID: {} | Candidate: {} | Confirmed: {} | "
                            "M4: {} | Spoof probability: {}".format(
                                track.track_id,
                                current_candidate,
                                track.confirmed_name,
                                anti.get("label", "PENDING"),
                                anti.get("probability_spoof", "N/A")
                            )
                        )

                        diag = m4_temporal.get_diagnostics(
                            track.track_id
                        )
                        stats = m4_extract_stats.get(
                            track.track_id, {}
                        )

                        attempts = stats.get("attempts", 0)
                        avg_ms = (
                            stats.get("total_extract_ms", 0.0) / attempts
                            if attempts else 0.0
                        )

                        print(
                            "  M4 DIAG | Samples: {}/{} | Resets: {} | "
                            "Reason: {} | Frame gap: {} | Time gap: {}".format(
                                diag.get("sample_count", 0),
                                diag.get("total_samples", 0),
                                diag.get("reset_count", 0),
                                diag.get("last_reset_reason", "NONE"),
                                diag.get("last_frame_gap"),
                                diag.get("last_time_gap")
                            )
                        )

                        print(
                            "  EXTRACT | Attempts: {} | OK: {} | "
                            "Fail: {} | Last: {:.1f} ms | Avg: {:.1f} ms".format(
                                attempts,
                                stats.get("success", 0),
                                stats.get("failures", 0),
                                stats.get("last_extract_ms", 0.0),
                                avg_ms
                            )
                        )

                        print(
                            "  RESULT | Predictions: {} | Errors: {} | "
                            "Last error: {}".format(
                                stats.get("predictions", 0),
                                stats.get("errors", 0),
                                stats.get("last_error", "NONE")
                            )
                        )

                print(
                    "So khuon mat xu ly: {} | Track dang theo doi: {}".format(
                        len(detections),
                        len(tracks)
                    )
                )

                last_report = now

    except KeyboardInterrupt:
        print("\nDa nhan Ctrl+C, dang dung chuong trinh...")

    finally:
        print("\n========== SAFE SHUTDOWN ==========")
        if "gesture_worker" in locals() and gesture_worker is not None:
            gesture_worker.close()
        if "web_preview" in locals() and web_preview is not None:
            web_preview.close()

        if motor is not None:
            motor.safe_off()

        if 'camera_stop' in locals() and camera_stop is not None:
            camera_stop.set()

        camera_thread_stopped = True

        if 'camera_thread' in locals() and camera_thread is not None:
            camera_thread.join(timeout=5.0)
            camera_thread_stopped = not camera_thread.is_alive()

        if camera_thread_stopped:
            print("CAMERA THREAD: STOPPED")

            if camera is not None:
                camera.release()
                print("CAMERA: RELEASED")
        else:
            print("WARNING: CAMERA THREAD STILL RUNNING")
            print("SKIP CAMERA RELEASE TO AVOID CONCURRENT ACCESS")

        if m4_worker is not None:
            worker_stopped = m4_worker.close(timeout=30.0)
            print("M4 BATCH WORKER STOPPED:", worker_stopped)

        if m4_temporal is not None:
            m4_temporal.close()
            print("M4 TEMPORAL: CLOSED")

        if trt_worker is not None:
            trt_stopped = trt_worker.close(timeout=30.0)
            print("TRT WORKER STOPPED:", trt_stopped)


if __name__ == "__main__":
    main()