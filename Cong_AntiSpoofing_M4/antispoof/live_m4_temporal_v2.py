import math
import statistics
from collections import deque

from antispoof.live_m4_antispoof_v1 import M4AntiSpoofModel


WINDOW_SIZE = 15
STRIDE = 8

MAX_FRAME_GAP = 6
MAX_TIME_GAP = 0.50

MIN_DURATION = 0.75
MAX_DURATION = 2.50

TEMPORAL_SIGNALS = ("ear", "mar", "yaw_deg")

TEMPORAL_STATS = (
    "mean",
    "std",
    "min",
    "max",
    "range",
    "first",
    "last",
    "delta",
    "mean_abs_diff",
    "std_diff",
    "max_abs_diff",
    "slope"
)

QUALITY_SIGNALS = (
    "sharpness_lap",
    "brightness",
    "contrast",
    "gradient_mean",
    "gradient_std"
)

QUALITY_STATS = ("mean", "std", "min", "max")


def calculate_stats(values, times):
    values = [float(v) for v in values]
    times = [float(t) for t in times]

    if len(values) != len(times) or len(values) < 2:
        raise ValueError("Du lieu tinh stats khong hop le")

    mean_value = statistics.mean(values)
    std_value = statistics.pstdev(values)

    diffs = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    abs_diffs = [abs(v) for v in diffs]

    mean_time = statistics.mean(times)

    denominator = sum(
        (t - mean_time) ** 2
        for t in times
    )

    if denominator > 0:
        slope = sum(
            (times[i] - mean_time) *
            (values[i] - mean_value)
            for i in range(len(values))
        ) / denominator
    else:
        slope = 0.0

    return {
        "mean": mean_value,
        "std": std_value,
        "min": min(values),
        "max": max(values),
        "range": max(values) - min(values),
        "first": values[0],
        "last": values[-1],
        "delta": values[-1] - values[0],
        "mean_abs_diff": statistics.mean(abs_diffs),
        "std_diff": (
            statistics.pstdev(diffs)
            if len(diffs) > 1 else 0.0
        ),
        "max_abs_diff": (
            max(abs_diffs) if abs_diffs else 0.0
        ),
        "slope": slope
    }


def build_window_features(samples):
    if len(samples) != WINDOW_SIZE:
        raise ValueError("Window phai co 30 mau")

    times = [float(s["time"]) for s in samples]

    duration = times[-1] - times[0]

    if not MIN_DURATION <= duration <= MAX_DURATION:
        raise ValueError(
            "Duration khong hop le: %.4f" % duration
        )

    features = {}

    # 36 temporal features: EAR, MAR, YAW
    for signal in TEMPORAL_SIGNALS:
        values = [s[signal] for s in samples]

        stats = calculate_stats(values, times)

        for stat_name in TEMPORAL_STATS:
            features[
                signal + "_" + stat_name
            ] = stats[stat_name]

    # 20 quality features
    for signal in QUALITY_SIGNALS:
        values = [float(s[signal]) for s in samples]

        prefix = "m3_" + signal

        features[prefix + "_mean"] = statistics.mean(values)
        features[prefix + "_std"] = statistics.pstdev(values)
        features[prefix + "_min"] = min(values)
        features[prefix + "_max"] = max(values)

    return features


class M4TemporalAntiSpoof(object):

    def __init__(self, model=None):
        self.model = model or M4AntiSpoofModel()

        self.buffers = {}
        self.last_predictions = {}

    def reset_track(self, track_id):
        self.buffers.pop(track_id, None)
        self.last_predictions.pop(track_id, None)

    def remove_expired(self, expired_track_ids):
        for track_id in expired_track_ids:
            self.reset_track(track_id)

    def add_sample(self, track_id, sample, frame_index, timestamp):
        if track_id is None:
            return None

        if sample is None:
            return None

        required = (
            "ear",
            "mar",
            "yaw_deg",
            "sharpness_lap",
            "brightness",
            "contrast",
            "gradient_mean",
            "gradient_std"
        )

        try:
            values = {
                key: float(sample[key])
                for key in required
            }
        except (KeyError, TypeError, ValueError):
            return None

        if not all(
            math.isfinite(value)
            for value in values.values()
        ):
            return None

        frame_index = int(frame_index)
        timestamp = float(timestamp)

        if not math.isfinite(timestamp):
            return None

        buffer = self.buffers.get(track_id)

        if buffer is None:
            buffer = {
                "samples": deque(maxlen=WINDOW_SIZE),
                "last_frame": None,
                "last_time": None,
                "since_prediction": 0,
                "total_samples": 0,
                "reset_count": 0,
                "last_reset_reason": "NONE",
                "last_frame_gap": None,
                "last_time_gap": None
            }
            self.buffers[track_id] = buffer

        last_frame = buffer["last_frame"]
        last_time = buffer["last_time"]

        if last_frame is not None:
            frame_gap = frame_index - last_frame
            time_gap = timestamp - last_time

            buffer["last_frame_gap"] = frame_gap
            buffer["last_time_gap"] = time_gap

            reset_reason = None
            if frame_gap <= 0:
                reset_reason = "NON_MONOTONIC_FRAME"
            elif frame_gap > MAX_FRAME_GAP:
                reset_reason = "FRAME_GAP"
            elif time_gap <= 0:
                reset_reason = "NON_MONOTONIC_TIME"
            elif time_gap > MAX_TIME_GAP:
                reset_reason = "TIME_GAP"

            if reset_reason is not None:
                buffer["samples"].clear()
                buffer["since_prediction"] = 0
                buffer["reset_count"] += 1
                buffer["last_reset_reason"] = reset_reason
                self.last_predictions.pop(track_id, None)

        record = dict(values)
        record["time"] = timestamp
        record["frame"] = frame_index

        buffer["samples"].append(record)
        buffer["total_samples"] += 1

        buffer["last_frame"] = frame_index
        buffer["last_time"] = timestamp

        buffer["since_prediction"] += 1

        if len(buffer["samples"]) < WINDOW_SIZE:
            return {
                "label": "PENDING",
                "probability_spoof": None,
                "sample_count": len(buffer["samples"])
            }

        if buffer["since_prediction"] < STRIDE:
            previous = self.last_predictions.get(track_id)

            if previous is not None:
                result = dict(previous)
                result["sample_count"] = WINDOW_SIZE
                result["fresh_prediction"] = False
                return result

            return {
                "label": "PENDING",
                "probability_spoof": None,
                "sample_count": WINDOW_SIZE
            }

        try:
            features = build_window_features(
                list(buffer["samples"])
            )

            prediction = self.model.predict(features)

        except (ValueError, KeyError, ArithmeticError) as exc:
            return {
                "label": "ERROR",
                "probability_spoof": None,
                "sample_count": len(buffer["samples"]),
                "error": str(exc)
            }

        prediction["sample_count"] = WINDOW_SIZE
        prediction["fresh_prediction"] = True

        self.last_predictions[track_id] = dict(prediction)

        buffer["since_prediction"] = 0

        return prediction

    def get_diagnostics(self, track_id):
        buffer = self.buffers.get(track_id)

        if buffer is None:
            return {
                "sample_count": 0,
                "total_samples": 0,
                "reset_count": 0,
                "last_reset_reason": "NO_BUFFER",
                "last_frame_gap": None,
                "last_time_gap": None
            }

        return {
            "sample_count": len(buffer["samples"]),
            "total_samples": buffer["total_samples"],
            "reset_count": buffer["reset_count"],
            "last_reset_reason": buffer["last_reset_reason"],
            "last_frame_gap": buffer["last_frame_gap"],
            "last_time_gap": buffer["last_time_gap"]
        }

    def close(self):
        self.buffers.clear()
        self.last_predictions.clear()
