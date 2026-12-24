"""Simple baselines for the photo classifier, on the same splits as the network (no neural network involved).

    majority   always predict the most common material in the training set
    colour     logistic regression on a 512-bin colour histogram of the same 224 x 224 input the network sees;
               the regularization strength C is chosen on the validation set (macro F1), then the test set is
               scored once

A network has to earn its place against the simplest model that could work. Run through classifier/evaluate.py.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare import NAMES, SEED

BINS = 8                                    # per channel: 8 x 8 x 8 = 512 colour cells
C_CANDIDATES = (0.01, 0.1, 1.0, 10.0)


def colour_histograms(pixels: np.ndarray) -> np.ndarray:
    """(n, H, W, 3) values 0-255 -> (n, 512) share of pixels in each colour cell."""
    q = np.clip(pixels, 0, 255).astype(np.int32) * BINS // 256
    cells = (q[..., 0] * BINS + q[..., 1]) * BINS + q[..., 2]
    hist = np.stack([np.bincount(c.ravel(), minlength=BINS ** 3) for c in cells]).astype(np.float64)
    return hist / hist.sum(axis=1, keepdims=True)


def _scores(y_true, y_pred) -> dict:
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=range(len(NAMES)), average="macro", zero_division=0))}


def run(features: dict[str, np.ndarray], labels: dict[str, np.ndarray]) -> dict:
    """features/labels keyed by train, validation and test. Returns validation and test scores per baseline."""
    y_train = labels["train"]
    majority = int(np.bincount(y_train, minlength=len(NAMES)).argmax())
    out = {"majority": {"predicts": NAMES[majority],
                        **{part: _scores(labels[part], np.full(len(labels[part]), majority))
                           for part in ("validation", "test")}}}
    tried = {}
    for c in C_CANDIDATES:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000,
                                                                   random_state=SEED))
        model.fit(features["train"], y_train)
        tried[c] = (_scores(labels["validation"], model.predict(features["validation"])), model)
    best_c = max(C_CANDIDATES, key=lambda c: (tried[c][0]["macro_f1"], -c))   # ties: the stronger regularization
    scores, model = tried[best_c]
    out["colour"] = {"C": best_c, "C_tried": {str(c): tried[c][0] for c in C_CANDIDATES},
                     "validation": scores, "test": _scores(labels["test"], model.predict(features["test"]))}
    return out
