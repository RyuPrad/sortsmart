"""Audit: are some test photos the same physical item as a training photo? Run after evaluate.py; no model choice.

TrashNet often has several photos of one item, taken minutes apart. prepare.py removes exact pixel duplicates, but
two shots of the same bottle can still land in different splits, which makes the test score a little optimistic.
For every test photo this finds the most similar training photo (cosine similarity of the saved model's pooled
MobileNetV2 features), reports test accuracy with and without the closest pairs, and draws the 20 closest pairs so a
person can judge whether they show the same item. The similarity comes from the trained model itself, so it also
favours photos the model finds easy; the figure, not the number, is the evidence of shared items.

    python -I classifier/near_duplicates.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import RAW, ROOT, read_rows  # noqa: E402
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from backend.inference import Classifier  # noqa: E402

RESULTS = ROOT / "results"
CUTOFFS = (0.95, 0.90, 0.85, 0.80)
SHOWN = 20


def pooled_features(cls: Classifier, rows, batch: int = 32) -> np.ndarray:
    scale = cls.model.get_layer("mobilenet_scaling")
    base = next(layer for layer in cls.model.layers if layer.name.startswith("mobilenetv2"))
    out = []
    for start in range(0, len(rows), batch):
        x = np.concatenate([cls.to_array((RAW / r[0]).read_bytes()) for r in rows[start:start + batch]])
        out.append(np.asarray(base(scale(x), training=False)))
    v = np.concatenate(out)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def contact_sheet(pairs, path: Path, width: int = 200, height: int = 150) -> None:
    cols = 4
    sheet = Image.new("RGB", (cols * (2 * width + 20), -(-len(pairs) // cols) * (height + 22)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, p in enumerate(pairs):
        r, c = divmod(k, cols)
        x0, y0 = c * (2 * width + 20), r * (height + 22)
        for j, name in enumerate((p["test_photo"], p["nearest_training_photo"])):
            with Image.open(RAW / name) as im:
                sheet.paste(im.convert("RGB").resize((width, height)), (x0 + j * width, y0 + 20))
        draw.text((x0 + 2, y0 + 3), f"{k + 1}. {p['similarity']:.3f}  test {Path(p['test_photo']).name}  |  "
                                    f"train {Path(p['nearest_training_photo']).name}", fill="black")
    sheet.save(path)


def main():
    cls = Classifier.load(ROOT / "models")
    train, test = read_rows("train"), read_rows("test")
    similarity = pooled_features(cls, test) @ pooled_features(cls, train).T
    best, nearest = similarity.max(axis=1), similarity.argmax(axis=1)
    predictions = {r["path"]: r for r in csv.DictReader((RESULTS / "classifier_predictions.csv").open(encoding="utf-8"))}
    correct = np.array([predictions[r[0]]["actual"] == predictions[r[0]]["predicted"] for r in test])
    pairs = [{"test_photo": test[i][0], "nearest_training_photo": train[nearest[i]][0],
              "similarity": round(float(best[i]), 4), "correct": bool(correct[i])} for i in np.argsort(-best)]
    summary = {"test_photos": len(test), "overall_accuracy": float(correct.mean()), "cutoffs": []}
    for cut in CUTOFFS:
        close = best >= cut
        summary["cutoffs"].append({"similarity_at_least": cut, "test_photos": int(close.sum()),
                                   "accuracy_close": float(correct[close].mean()) if close.any() else None,
                                   "accuracy_others": float(correct[~close].mean())})
    with (RESULTS / "near_duplicates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    (RESULTS / "near_duplicates.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    contact_sheet(pairs[:SHOWN], RESULTS / "near_duplicates_top20.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
