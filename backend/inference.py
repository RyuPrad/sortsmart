"""Loading the saved waste classifier once, and running it on one uploaded photo.

This module knows nothing about HTTP. backend/main.py turns its results and errors into responses.

The classifier folder (models/ by default) contains two files:
    waste_classifier.keras    input (None, H, W, 3) raw RGB values 0-255, output (None, n_classes) softmax
    classifier_meta.json      {"version", "class_names" (model output order), "input_size": [H, W],
                               "preprocessing": "inside_model", "low_confidence_threshold" (optional, chosen on
                               validation photos by classifier/evaluate.py), ...}
"""
from __future__ import annotations

import io
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import shown_path

MODEL_FILE = "waste_classifier.keras"
META_FILE = "classifier_meta.json"
ACCEPTED_FORMATS = {"JPEG", "PNG", "WEBP"}
REQUIRED_META = ("version", "class_names", "input_size", "preprocessing")


class ClassifierNotReady(RuntimeError):
    """The saved model or its metadata is missing, or they do not match each other."""


class InvalidImage(ValueError):
    """The upload is not a usable JPEG, PNG or WebP photo."""


def read_meta(folder: Path) -> dict:
    try:
        meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ClassifierNotReady(f"{META_FILE} could not be read ({type(exc).__name__}).") from exc
    if not isinstance(meta, dict):
        raise ClassifierNotReady(f"{META_FILE} must contain a JSON object.")
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ClassifierNotReady(f"{META_FILE} is missing {', '.join(missing)}.")
    if meta["preprocessing"] != "inside_model":
        raise ClassifierNotReady('The backend sends raw RGB values 0-255, so the model must contain its own '
                                 'preprocessing and classifier_meta.json must say "preprocessing": "inside_model".')
    return meta


@dataclass
class Classifier:
    model: object
    class_names: list[str]
    input_size: tuple[int, int]
    version: str
    stand_in: bool = False
    max_pixels: int = 40_000_000
    low_confidence_threshold: float | None = None     # below it the result is marked unsure; None = never marked
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def load(cls, folder: str | Path, max_pixels: int = 40_000_000) -> "Classifier":
        folder = Path(folder)
        missing = [name for name in (MODEL_FILE, META_FILE) if not (folder / name).exists()]
        if missing:
            raise ClassifierNotReady(
                f"{' and '.join(missing)} not found in {shown_path(folder)}/. Restore the saved classifier, or set "
                "CLASSIFIER_DIR=models/standin after running python scripts/make_standin_model.py.")
        meta = read_meta(folder)
        import keras
        try:
            model = keras.saving.load_model(folder / MODEL_FILE)
        except Exception as exc:  # noqa: BLE001  (a damaged or incompatible file: report it, keep the server up)
            raise ClassifierNotReady(f"{MODEL_FILE} could not be loaded ({type(exc).__name__}). Restore the file "
                                     "from the repository or retrain the classifier.") from exc
        threshold = meta.get("low_confidence_threshold")
        if threshold is not None and not 0 < float(threshold) < 1:
            raise ClassifierNotReady(f"low_confidence_threshold in {META_FILE} must be between 0 and 1.")
        clf = cls(model, list(meta["class_names"]), tuple(int(v) for v in meta["input_size"]), str(meta["version"]),
                  bool(meta.get("stand_in", False)), max_pixels,
                  None if threshold is None else float(threshold))
        clf.check_model()
        return clf

    def check_model(self) -> None:
        h, w = self.input_size
        if tuple(self.model.input_shape) != (None, h, w, 3):
            raise ClassifierNotReady(f"The model expects input {self.model.input_shape}, but {META_FILE} says "
                                     f"(None, {h}, {w}, 3).")
        if self.model.output_shape[-1] != len(self.class_names):
            raise ClassifierNotReady(f"The model has {self.model.output_shape[-1]} outputs, but {META_FILE} lists "
                                     f"{len(self.class_names)} class names.")

    def to_array(self, data: bytes) -> np.ndarray:
        """Photo bytes -> float32 array (1, H, W, 3) with values 0-255, resized like the training pipeline."""
        if not data:
            raise InvalidImage("The file is empty.")
        try:
            with Image.open(io.BytesIO(data)) as img:
                if img.format not in ACCEPTED_FORMATS:
                    raise InvalidImage(f"Unsupported image type ({img.format or 'unknown'}). Use JPEG, PNG or WebP.")
                width, height = img.size
                if width * height > self.max_pixels:
                    raise InvalidImage(f"The image is too large ({width} x {height} pixels).")
                upright = ImageOps.exif_transpose(img)
                rgb = np.asarray(upright.convert("RGB"), dtype="float32")
        except InvalidImage:
            raise
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
            raise InvalidImage("The file is not a readable image.") from exc
        import tensorflow as tf
        resized = tf.image.resize(rgb[None, ...], self.input_size, method="bilinear")
        return resized.numpy().astype("float32")

    def predict(self, data: bytes) -> dict:
        x = self.to_array(data)
        with self._lock:
            probs = np.asarray(self.model(x, training=False), dtype="float64")[0]
        valid = (probs.shape == (len(self.class_names),) and np.all(np.isfinite(probs))
                 and probs.min() >= -1e-6 and abs(probs.sum() - 1.0) < 1e-3)
        if not valid:
            raise RuntimeError("The classifier did not return a probability for each class (softmax expected).")
        best = int(np.argmax(probs))
        confidence = round(float(probs[best]), 4)
        threshold = self.low_confidence_threshold
        return {
            "label": self.class_names[best],
            "confidence": confidence,
            "probabilities": {name: round(float(p), 4) for name, p in zip(self.class_names, probs)},
            "low_confidence": threshold is not None and confidence < threshold,
            "low_confidence_threshold": threshold,
            "model_version": self.version,
            "stand_in": self.stand_in,
        }
