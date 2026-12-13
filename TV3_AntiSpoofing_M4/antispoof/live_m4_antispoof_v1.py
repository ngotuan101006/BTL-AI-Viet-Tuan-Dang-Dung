import os
import numpy as np


MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "m4_face_quality_model_v1.npz"
)


class M4AntiSpoofModel(object):

    def __init__(self, model_path=MODEL_PATH):
        if not os.path.isfile(model_path):
            raise IOError("Khong tim thay M4 model: " + model_path)

        data = np.load(model_path)

        self.feature_names = [
            str(name) for name in data["feature_names"]
        ]

        self.mean = np.asarray(data["mean"], dtype=np.float64)
        self.std = np.asarray(data["std"], dtype=np.float64)
        self.weights = np.asarray(data["weights"], dtype=np.float64)
        self.bias = float(data["bias"][0])
        self.threshold = float(data["threshold"][0])

        count = len(self.feature_names)

        if not (
            len(self.mean) == count
            and len(self.std) == count
            and len(self.weights) == count
        ):
            raise ValueError("Model co kich thuoc feature khong dong nhat")

        if not (
            np.isfinite(self.mean).all()
            and np.isfinite(self.std).all()
            and np.isfinite(self.weights).all()
            and np.isfinite(self.bias)
        ):
            raise ValueError("Model chua NaN hoac Inf")

        if np.any(self.std <= 0):
            raise ValueError("Model co std khong hop le")

        data.close()

    def predict(self, features):
        missing = [
            name for name in self.feature_names
            if name not in features
        ]

        if missing:
            raise ValueError(
                "Thieu feature: " + ", ".join(missing)
            )

        x = np.asarray(
            [float(features[name]) for name in self.feature_names],
            dtype=np.float64
        )

        if not np.isfinite(x).all():
            raise ValueError("Input feature chua NaN hoac Inf")

        x = np.clip(
            (x - self.mean) / self.std,
            -8.0,
            8.0
        )

        z = float(np.dot(x, self.weights) + self.bias)

        z = np.clip(z, -35.0, 35.0)

        probability = float(
            1.0 / (1.0 + np.exp(-z))
        )

        label = (
            "SPOOF"
            if probability >= self.threshold
            else "REAL"
        )

        return {
            "label": label,
            "probability_spoof": probability,
            "threshold": self.threshold
        }
