import threading
import queue
import time
import numpy as np

from antispoof.live_m4_crop_features_v1 import (
    M4CropFeatureExtractorV1,
    prepare_face_roi,
    prepare_quality_roi
)


class M4BatchWorkerV2(object):

    def __init__(self, gpu_lock=None):
        self.gpu_lock = gpu_lock if gpu_lock is not None else threading.Lock()
        self.jobs = queue.Queue(maxsize=2)
        self.results = queue.Queue(maxsize=8)

        self.stop_event = threading.Event()
        self.ready_event = threading.Event()

        self.error = None
        self.dropped_jobs = 0
        self.dropped_results = 0

        self.thread = threading.Thread(
            target=self._run,
            name="M4BatchWorkerV2",
            daemon=True
        )
        self.thread.start()

    def _publish(self, result):
        while not self.stop_event.is_set():
            try:
                self.results.put(result, timeout=0.1)
                return True
            except queue.Full:
                continue

        return False

    def _run(self):
        extractor = None

        try:
            with self.gpu_lock:
                print("M4 WORKER: CREATING ONE FACEMESH", flush=True)
                extractor = M4CropFeatureExtractorV1()
                print("M4 WORKER: FACEMESH CREATED", flush=True)

                warmup = np.zeros((512, 512, 3), dtype=np.uint8)
                started = time.perf_counter()
                extractor.face_mesh.process(warmup)
                elapsed = (time.perf_counter() - started) * 1000.0
                print(
                    "M4 WORKER WARMUP: {:.1f} ms".format(elapsed),
                    flush=True
                )

            self.ready_event.set()
            print("M4 CROP WORKER: READY", flush=True)

            while not self.stop_event.is_set():
                try:
                    job = self.jobs.get(timeout=0.1)
                except queue.Empty:
                    continue

                if job is None:
                    break

                frame, items, frame_index, timestamp = job
                started = time.monotonic()

                extractor.last_batch_timing = {}
                samples = {}
                errors = {}
                prepared_items = []
                prep_errors = {}

                crop_started = time.perf_counter()

                for index, item in enumerate(items):
                    track_id, epoch, box = item

                    try:
                        face_roi, transform = prepare_face_roi(frame, box)
                        quality_roi = prepare_quality_roi(frame, box)

                        if (
                            face_roi is None
                            or transform is None
                            or quality_roi is None
                        ):
                            prep_errors[index] = "INVALID_CROP"

                        prepared_items.append((
                            track_id,
                            epoch,
                            face_roi,
                            transform,
                            quality_roi
                        ))

                    except Exception as exc:
                        prep_errors[index] = str(exc)
                        prepared_items.append((
                            track_id,
                            epoch,
                            None,
                            None,
                            None
                        ))

                crop_ms = (
                    time.perf_counter() - crop_started
                ) * 1000.0

                for index, item in enumerate(prepared_items):
                    track_id, epoch, face_roi, transform, quality_roi = item

                    if face_roi is None or quality_roi is None:
                        samples[index] = None
                        errors[index] = prep_errors.get(
                            index, "INVALID_CROP"
                        )
                        continue

                    try:
                        with self.gpu_lock:
                            samples[index] = extractor.extract_prepared(
                                face_roi,
                                transform,
                                quality_roi
                            )
                    except Exception as exc:
                        samples[index] = None
                        errors[index] = str(exc)

                result = {
                    "frame_index": frame_index,
                    "timestamp": timestamp,
                    "track_ids": [item[0] for item in prepared_items],
                    "epochs": [item[1] for item in prepared_items],
                    "samples": samples,
                    "timing": dict(extractor.last_batch_timing),
                    "crop_ms": crop_ms,
                    "errors": errors,
                    "elapsed_ms": (
                        time.monotonic() - started
                    ) * 1000.0,
                    "age_ms": (
                        time.monotonic() - timestamp
                    ) * 1000.0
                }

                self._publish(result)

        except Exception as exc:
            self.error = str(exc)
            self.ready_event.set()
            print("M4 WORKER ERROR:", self.error)

        finally:
            if extractor is not None:
                with self.gpu_lock:
                    extractor.close()

    def wait_ready(self, timeout=30.0):
        if not self.ready_event.wait(timeout):
            return False
        return self.error is None

    def submit(self, frame, items, frame_index, timestamp):
        if (
            self.stop_event.is_set()
            or self.error is not None
            or not self.ready_event.is_set()
            or frame is None
            or not items
        ):
            return False

        if self.jobs.full():
            self.dropped_jobs += 1
            return False

        queued_items = []

        for item in items:
            track_id, box, epoch = item
            box_snapshot = tuple(float(v) for v in box)

            queued_items.append((
                track_id,
                int(epoch),
                box_snapshot
            ))

        job = (
            frame,
            queued_items,
            int(frame_index),
            float(timestamp)
        )

        try:
            self.jobs.put_nowait(job)
            return True
        except queue.Full:
            self.dropped_jobs += 1
            return False

    def release_track(self, track_id):
        return None

    def get_results(self):
        output = []

        while True:
            try:
                output.append(self.results.get_nowait())
            except queue.Empty:
                break

        return output

    def close(self, timeout=10.0):
        self.stop_event.set()

        try:
            self.jobs.put_nowait(None)
        except queue.Full:
            pass

        self.thread.join(timeout=timeout)
        return not self.thread.is_alive()