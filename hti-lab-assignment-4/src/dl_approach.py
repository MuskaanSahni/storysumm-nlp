"""Deep-learning approach to emotion recognition.

Architecture and weights
------------------------
The classifier is the FER-2013 expression CNN published with DeepFace
(https://github.com/serengil/deepface), i.e. option (i) in the assignment
brief.  It is a 6-conv / 3-dense VGG-style network trained on the FER-2013
training split (28,709 48x48 grayscale images, 7 classes) and is used here
exactly as published -- weights frozen, no fine-tuning on CK+.

    Conv2D(64, 5x5, relu)            48x48x1  -> 44x44x64
    MaxPooling2D(5x5, stride 2)               -> 20x20x64
    Conv2D(64, 3x3, relu) x2                  -> 16x16x64
    AveragePooling2D(3x3, stride 2)           ->  7x7x64
    Conv2D(128, 3x3, relu) x2                 ->  3x3x128
    AveragePooling2D(3x3, stride 2)           ->  1x1x128
    Flatten -> Dense(1024, relu) -> Dropout(0.2)
            -> Dense(1024, relu) -> Dropout(0.2)
            -> Dense(7, softmax)

Face detection
--------------
CK+ frames are 640x490 with a large amount of background, and the CNN expects a
tight 48x48 face crop, so each frame is first passed through the OpenCV Haar
cascade frontal-face detector that ships with opencv-python.  If detection
fails the frame is centre-cropped to a square instead, so every one of the 902
images still receives a prediction.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tf_keras as keras  # Keras 2 API -- reads the published legacy .h5 weights

WEIGHTS_URL = (
    "https://github.com/serengil/deepface_models/releases/download/v1.0/"
    "facial_expression_model_weights.h5"
)

#: Output order of the published FER-2013 model.
DEEPFACE_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

#: DeepFace label -> the canonical CK+ label names used in this report.
LABEL_ALIASES = {
    "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happiness",
    "sad": "sadness",
    "surprise": "surprise",
    "neutral": "neutral",
}

INPUT_SIZE = 48


def build_model() -> keras.Sequential:
    """Re-create the published DeepFace FER-2013 architecture."""
    m = keras.Sequential(
        [
            keras.layers.Conv2D(
                64, (5, 5), activation="relu", input_shape=(INPUT_SIZE, INPUT_SIZE, 1)
            ),
            keras.layers.MaxPooling2D(pool_size=(5, 5), strides=(2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation="relu"),
            keras.layers.Conv2D(64, (3, 3), activation="relu"),
            keras.layers.AveragePooling2D(pool_size=(3, 3), strides=(2, 2)),
            keras.layers.Conv2D(128, (3, 3), activation="relu"),
            keras.layers.Conv2D(128, (3, 3), activation="relu"),
            keras.layers.AveragePooling2D(pool_size=(3, 3), strides=(2, 2)),
            keras.layers.Flatten(),
            keras.layers.Dense(1024, activation="relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(1024, activation="relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(len(DEEPFACE_LABELS), activation="softmax"),
        ]
    )
    return m


def load_model(weights_path: str) -> keras.Sequential:
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"{weights_path} not found -- download it from {WEIGHTS_URL}"
        )
    model = build_model()
    model.load_weights(weights_path)
    return model


#: OpenCV 5 no longer ships the Haar cascade XMLs inside the wheel, so the
#: canonical file is vendored next to the model weights.
CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/"
    "haarcascade_frontalface_default.xml"
)


def _default_cascade_path() -> str:
    bundled = os.path.join(
        getattr(cv2, "data", None).haarcascades if hasattr(cv2, "data") else "",
        "haarcascade_frontalface_default.xml",
    )
    if os.path.exists(bundled):
        return bundled
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models", "haarcascade_frontalface_default.xml",
    )


class FaceCropper:
    """Haar-cascade frontal face detector with a centre-crop fallback."""

    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 5,
                 cascade_path: str | None = None):
        cascade_path = cascade_path or _default_cascade_path()
        self._cascade = cv2.CascadeClassifier(cascade_path)
        if self._cascade.empty():
            raise RuntimeError(
                f"failed to load Haar cascade from {cascade_path} -- "
                f"download it from {CASCADE_URL}"
            )
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors

    def crop(self, gray: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return (square face crop, whether the detector actually fired)."""
        faces = self._cascade.detectMultiScale(
            gray, scaleFactor=self.scale_factor, minNeighbors=self.min_neighbors
        )
        if len(faces) > 0:
            # Largest detection wins -- CK+ frames contain a single subject.
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            return gray[y : y + h, x : x + w], True

        h, w = gray.shape[:2]
        side = min(h, w)
        top, left = (h - side) // 2, (w - side) // 2
        return gray[top : top + side, left : left + side], False


class DeepEmotionClassifier:
    """End-to-end image -> emotion label predictor."""

    def __init__(self, weights_path: str):
        self.model = load_model(weights_path)
        self.cropper = FaceCropper()

    def preprocess(self, image_path: str) -> tuple[np.ndarray | None, bool]:
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            return None, False
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        face, detected = self.cropper.crop(gray)
        face = cv2.resize(face, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        # Same preprocessing as DeepFace: scale to [0, 1], single channel.
        x = face.astype("float32") / 255.0
        return x[None, :, :, None], detected

    def predict_batch(
        self, image_paths: list[str], batch_size: int = 64
    ) -> tuple[list[str], np.ndarray, list[bool]]:
        """Return (labels, softmax probabilities, face-detected flags)."""
        tensors, detected_flags = [], []
        for path in image_paths:
            x, detected = self.preprocess(path)
            if x is None:
                raise FileNotFoundError(path)
            tensors.append(x[0])
            detected_flags.append(detected)

        probs = self.model.predict(
            np.stack(tensors), batch_size=batch_size, verbose=0
        )
        labels = [LABEL_ALIASES[DEEPFACE_LABELS[i]] for i in probs.argmax(axis=1)]
        return labels, probs, detected_flags
