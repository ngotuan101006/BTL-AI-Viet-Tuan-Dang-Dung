import time
import numpy as np
from collections import deque


class FaceTrack:
    def __init__(self, track_id, box, max_history=6):
        self.track_id = track_id
        self.box = np.asarray(box, dtype=np.float32)

        self.previous_center = self.get_center(self.box)
        self.velocity = np.zeros(2, dtype=np.float32)

        self.history = deque(maxlen=max_history)
        self.embedding_history = deque(maxlen=12)

        self.hits = 0
        self.missed = 0
        self.confirmed_name = "UNKNOWN"
        self.occluded = False
        self.last_seen_time = time.monotonic()
        self.last_arcface_time = 0.0

    @staticmethod
    def get_center(box):
        x1, y1, x2, y2 = box
        return np.array(
            [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
            dtype=np.float32
        )

    def predicted_box(self):
        damping = 0.85 ** min(self.missed, 10)
        shift = self.velocity * damping
        return self.box + np.array(
            [shift[0], shift[1], shift[0], shift[1]],
            dtype=np.float32
        )

    def add_embedding(self, embedding):
        if embedding is None or self.occluded:
            return

        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if embedding.size != 512 or not np.all(np.isfinite(embedding)):
            return

        norm = float(np.linalg.norm(embedding))
        if norm < 1e-12:
            return

        embedding = embedding / norm
        self.embedding_history.append(embedding.copy())

    def similarity(self, embedding):
        if embedding is None or not self.embedding_history:
            return None

        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if embedding.size != 512 or not np.all(np.isfinite(embedding)):
            return None

        norm = float(np.linalg.norm(embedding))
        if norm < 1e-12:
            return None

        embedding = embedding / norm
        scores = [
            float(np.dot(old_embedding, embedding))
            for old_embedding in self.embedding_history
        ]
        return max(scores)

    def apply_recognition(self, candidate, embedding=None, timestamp=None):
        if candidate is None or self.occluded:
            return

        self.history.append(candidate)
        self.confirm_identity()
        self.add_embedding(embedding)
        if timestamp is not None:
            self.last_arcface_time = float(timestamp)

    def update(self, box, candidate=None, embedding=None):
        new_box = np.asarray(box, dtype=np.float32)
        new_center = self.get_center(new_box)

        measured_velocity = new_center - self.previous_center
        self.velocity = 0.5 * self.velocity + 0.5 * measured_velocity

        self.previous_center = new_center
        self.box = new_box

        if candidate is not None:
            self.apply_recognition(candidate, embedding, time.monotonic())

        self.hits += 1
        self.missed = 0
        self.last_seen_time = time.monotonic()

    def confirm_identity(self):
        counts = {}
        for name in self.history:
            if name != "UNKNOWN":
                counts[name] = counts.get(name, 0) + 1

        if not counts:
            self.confirmed_name = "UNKNOWN"
            return

        best_count = max(counts.values())
        best_names = [
            name for name, count in counts.items()
            if count == best_count
        ]

        if best_count >= 4 and len(best_names) == 1:
            self.confirmed_name = best_names[0]
        else:
            self.confirmed_name = "UNKNOWN"


class FaceTracker:
    def __init__(
        self,
        iou_threshold=0.05,
        max_missed=45,
        max_history=6
    ):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.max_history = max_history

        self.tracks = {}
        self.next_track_id = 1

    @staticmethod
    def calculate_iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        x1 = max(ax1, bx1)
        y1 = max(ay1, by1)
        x2 = min(ax2, bx2)
        y2 = min(ay2, by2)

        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

        union = area_a + area_b - intersection
        if union <= 0.0:
            return 0.0

        return intersection / union

    @staticmethod
    def calculate_distance(box_a, box_b):
        center_a = FaceTrack.get_center(box_a)
        center_b = FaceTrack.get_center(box_b)

        distance = float(np.linalg.norm(center_a - center_b))

        wa = max(1.0, box_a[2] - box_a[0])
        ha = max(1.0, box_a[3] - box_a[1])
        wb = max(1.0, box_b[2] - box_b[0])
        hb = max(1.0, box_b[3] - box_b[1])

        scale = max(
            80.0,
            float(np.sqrt(wa * ha)),
            float(np.sqrt(wb * hb))
        )

        return distance / scale

    def _update_occlusion_flags(self):
        active_tracks = [t for t in self.tracks.values() if t.missed == 0]
        for t in active_tracks:
            t.occluded = False

        n = len(active_tracks)
        for i in range(n):
            for j in range(i + 1, n):
                iou = self.calculate_iou(
                    active_tracks[i].box,
                    active_tracks[j].box
                )
                if iou >= 0.35:
                    active_tracks[i].occluded = True
                    active_tracks[j].occluded = True

    def calculate_match_cost(self, track, detection):
        detection_box = np.asarray(detection["box"], dtype=np.float32)
        candidate = detection.get("candidate")
        embedding = detection.get("embedding")

        if (
            track.confirmed_name != "UNKNOWN"
            and candidate not in (None, "UNKNOWN")
            and candidate != track.confirmed_name
        ):
            return None

        if track.missed > 2:
            predicted = track.predicted_box()
            distance = self.calculate_distance(predicted, detection_box)
            iou = self.calculate_iou(predicted, detection_box)

            similarity = track.similarity(embedding)
            if similarity is not None:
                if similarity < 0.45:
                    return None
                return (
                    0.80 * (1.0 - similarity) / 2.0 +
                    0.20 * min(distance / 3.0, 1.0)
                )

            if track.missed <= 8 and (iou >= 0.35 or distance <= 0.45):
                return 0.40 + 0.40 * distance + 0.20 * (1.0 - iou)

            return None

        predicted = track.predicted_box()
        normalized_distance = self.calculate_distance(predicted, detection_box)

        if normalized_distance > 1.5:
            return None

        iou = self.calculate_iou(predicted, detection_box)

        if embedding is None:
            embedding_cost = 0.5
        else:
            similarity = track.similarity(embedding)
            if similarity is not None and similarity < 0.35 and iou < 0.3:
                return None
            embedding_cost = (
                0.5 if similarity is None
                else (1.0 - similarity) / 2.0
            )

        cost = (
            0.55 * normalized_distance +
            0.25 * (1.0 - iou) +
            0.20 * embedding_cost
        )
        return cost

    def update_with_matches(self, detections):
        used_tracks = set()
        used_detections = set()
        matches = []
        detection_to_track_id = {}

        hinted_track_ids = {
            detection.get("track_id_hint")
            for detection in detections
            if detection.get("track_id_hint") is not None
        }

        for track_id, track in self.tracks.items():
            for index, detection in enumerate(detections):
                hint = detection.get("track_id_hint")

                if hint is not None and hint != track_id:
                    continue

                if hint is None and track_id in hinted_track_ids:
                    continue

                cost = self.calculate_match_cost(track, detection)
                if cost is not None:
                    matches.append((cost, track_id, index))

        matches.sort(key=lambda item: item[0])

        for cost, track_id, index in matches:
            if track_id in used_tracks or index in used_detections:
                continue

            detection = detections[index]
            self.tracks[track_id].update(
                detection["box"],
                detection.get("candidate"),
                detection.get("embedding")
            )

            used_tracks.add(track_id)
            used_detections.add(index)
            detection_to_track_id[index] = track_id

        for index, detection in enumerate(detections):
            if index in used_detections:
                continue

            track_id = self.next_track_id
            track = FaceTrack(
                track_id,
                detection["box"],
                self.max_history
            )
            track.update(
                detection["box"],
                detection.get("candidate"),
                detection.get("embedding")
            )

            self.tracks[track_id] = track
            used_tracks.add(track_id)
            used_detections.add(index)
            detection_to_track_id[index] = track_id
            self.next_track_id += 1

        expired_track_ids = []
        for track_id, track in list(self.tracks.items()):
            if track_id not in used_tracks:
                track.missed += 1

            if track.missed > self.max_missed:
                expired_track_ids.append(track_id)

        for track_id in expired_track_ids:
            del self.tracks[track_id]

        self._update_occlusion_flags()

        return (
            list(self.tracks.values()),
            detection_to_track_id,
            expired_track_ids
        )

    def update(self, detections):
        tracks, _, _ = self.update_with_matches(detections)
        return tracks