"""Save an UNTRAINED stand-in classifier in models/standin/, with the same input and output as the real model.

    python scripts/make_standin_model.py
    then put CLASSIFIER_DIR=models/standin in .env

This model is for tests. Its predictions are meaningless. The health and classification endpoints
both flag the stand-in so clients can distinguish it from the trained model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
INPUT_SIZE = (224, 224)


def build_standin(input_size=INPUT_SIZE, n_classes=len(CLASS_NAMES), seed=42):
    import keras
    from keras import layers
    keras.utils.set_random_seed(seed)
    return keras.Sequential([
        keras.Input(shape=(*input_size, 3)),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(4, 3, strides=4, activation="relu"),
        layers.GlobalAveragePooling2D(),
        layers.Dense(n_classes, activation="softmax"),
    ], name="standin_classifier")


def save_standin(folder: Path, input_size=INPUT_SIZE, class_names=CLASS_NAMES) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    build_standin(input_size, len(class_names)).save(folder / "waste_classifier.keras")
    meta = {"version": "stand-in-untrained", "class_names": list(class_names), "input_size": list(input_size),
            "preprocessing": "inside_model", "stand_in": True}
    (folder / "classifier_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


if __name__ == "__main__":
    out = save_standin(ROOT / "models" / "standin")
    print(f"saved an untrained stand-in in {out.relative_to(ROOT).as_posix()}/ (set CLASSIFIER_DIR=models/standin in .env)")
    sys.exit(0)
