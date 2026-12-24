"""Offline checks of the final classifier. They do not use the raw data or contact Gemini."""
import csv
import hashlib
import json
from collections import Counter

import numpy as np
import pytest

from backend.inference import Classifier
from classifier.prepare import NAMES, OUT, ROOT, exclude_duplicates, read_rows, split, verify
from conftest import FakeAssistant, image_bytes
from data import download_trashnet


def load_json(path):
    return (ROOT / path).read_text(encoding="utf-8")


def test_downloader_leaves_partial_dataset_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr(download_trashnet, "OUT", tmp_path)
    monkeypatch.setattr(download_trashnet.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    partial = tmp_path / "partial.jpg"
    partial.write_bytes(b"keep")
    with pytest.raises(SystemExit, match="incomplete dataset"):
        download_trashnet.main()
    assert partial.read_bytes() == b"keep"


def test_deduplication_handles_conflicting_materials():
    groups = {"a": [("glass/1.jpg", "glass", "a"), ("metal/2.jpg", "metal", "a")],
              "b": [("glass/3.jpg", "glass", "b"), ("glass/4.jpg", "glass", "b")]}
    kept, removed = exclude_duplicates(groups)
    assert kept == [("glass/3.jpg", "glass", "b")]
    assert [r[-1] for r in removed] == ["conflicting labels", "conflicting labels", "same label duplicate"]


def test_manifests_are_disjoint_stratified_and_reproducible():
    parts = {s: read_rows(s) for s in ("train", "validation", "test")}
    verify(parts)
    assert list(map(len, parts.values())) == [1764, 378, 379]
    all_rows = sorted(sum(parts.values(), []))
    assert split(all_rows) == parts
    excluded = read_rows("excluded")
    assert Counter(Counter(r[2] for r in excluded).values()) == {2: 3}
    assert not {r[2] for r in all_rows}.intersection(r[2] for r in excluded)
    for name in NAMES:
        total = sum(r[1] == name for r in all_rows)
        for key, proportion in zip(parts, (0.70, 0.15, 0.15)):
            assert abs(sum(r[1] == name for r in parts[key]) - proportion * total) <= 1.5


def test_model_selection_did_not_use_test_scores():
    tr = json.loads(load_json("results/classifier_training.json"))
    best = max(tr["history"], key=lambda r: (r["val_macro_f1"], -r["val_loss"]))
    assert best == tr["selected"]
    assert not any("test" in key for epoch in tr["history"] for key in epoch)
    for part, digest in tr["manifest_sha256"].items():
        assert hashlib.sha256((OUT / f"{part}.csv").read_bytes()).hexdigest() == digest
    meta = json.loads(load_json("models/classifier_meta.json"))
    assert meta["best"] == best and meta["stand_in"] is False
    assert hashlib.sha256((ROOT / "models/waste_classifier.keras").read_bytes()).hexdigest() == meta["model_sha256"]
    reload_data = json.loads(load_json("results/reload_verification.json"))
    assert reload_data["stand_in"] is False
    assert reload_data["images_checked"] == 12 and reload_data["max_diff_vs_reference"] <= 0.0001


def test_all_held_out_scores_can_be_recomputed():
    result = json.loads(load_json("results/classifier_test.json"))
    assert result["test_sha256"] == hashlib.sha256((OUT / "test.csv").read_bytes()).hexdigest()
    assert result["model_sha256"] == json.loads(load_json("models/classifier_meta.json"))["model_sha256"]
    assert tuple(result["names"]) == NAMES
    predictions = list(csv.DictReader(load_json("results/classifier_predictions.csv").splitlines()))
    assert [(p["path"], p["actual"]) for p in predictions] == [r[:2] for r in read_rows("test")]
    matrix = np.zeros((6, 6), dtype=int)
    for row in predictions:
        probs = np.array([float(row[n]) for n in NAMES])
        assert np.all(probs >= 0) and abs(probs.sum() - 1) < 0.001
        assert float(row["confidence"]) == max(probs) == float(row[row["predicted"]])
        matrix[NAMES.index(row["actual"]), NAMES.index(row["predicted"])] += 1
    assert matrix.tolist() == result["confusion"]
    assert matrix.sum() == result["n"] == 379 and matrix.trace() == result["correct"]
    assert matrix.trace() / matrix.sum() == pytest.approx(result["accuracy"])
    f1 = 2 * matrix.diagonal() / (matrix.sum(axis=0) + matrix.sum(axis=1))
    assert f1.mean() == pytest.approx(result["macro_f1"])


def test_trained_model_inference_and_session(make_client):
    instance = Classifier.load(ROOT / "models")
    assert not instance.stand_in and tuple(instance.class_names) == NAMES
    chat = FakeAssistant()
    client = make_client(clf=instance, assistant=chat)
    assert client.get("/api/health").json()["classifier"]["stand_in"] is False
    response = client.post("/api/classify", files={"file": ("test.png", image_bytes("PNG"), "image/png")},
                           data={"session_id": "rehearsal"})
    assert response.status_code == 200
    prediction = response.json()
    assert prediction["stand_in"] is False and prediction["model_version"] == instance.version
    assert set(prediction["probabilities"]) == set(NAMES)
    threshold = json.loads(load_json("models/classifier_meta.json"))["low_confidence_threshold"]
    assert prediction["low_confidence_threshold"] == threshold
    assert prediction["low_confidence"] == (prediction["confidence"] < threshold)
    client.post("/api/chat", json={"message": "How sure is it?", "session_id": "rehearsal"})
    assert chat.calls[-1]["last_prediction"]["probabilities"] == prediction["probabilities"]
    client.post("/api/chat", json={"message": "How sure is it?", "session_id": "separate"})
    assert chat.calls[-1]["last_prediction"] is None


# ------------------------------------------------------------------ review fixes: loss logging, threshold, baselines
def test_epoch_loss_is_the_mean_over_every_example():
    from classifier.train import epoch_loss
    assert epoch_loss([1.0, 3.0], [8, 8]) == pytest.approx(2.0)
    assert epoch_loss([0.5, 4.0], [8, 4]) == pytest.approx((0.5 * 8 + 4.0 * 4) / 12)   # a short last batch
    assert epoch_loss([0.2, 0.2, 0.2], [64, 64, 16]) == pytest.approx(0.2)


def test_stored_history_says_which_training_loss_it_holds():
    tr = json.loads(load_json("results/classifier_training.json"))
    for epoch in tr["history"]:
        assert "train_loss" in epoch or ("last_batch_loss" in epoch and "loss_note" in tr)


def test_unsure_threshold_follows_the_rule_on_validation_photos():
    from classifier.evaluate import choose_unsure_threshold
    rows = list(csv.DictReader(load_json("results/classifier_validation_predictions.csv").splitlines()))
    assert [(r["path"], r["actual"]) for r in rows] == [r[:2] for r in read_rows("validation")]
    chosen = choose_unsure_threshold([float(r["confidence"]) for r in rows], [r["actual"] == r["predicted"] for r in rows])
    meta = json.loads(load_json("models/classifier_meta.json"))
    assert meta["low_confidence_threshold"] == chosen and "validation" in meta["low_confidence_rule"]
    assert choose_unsure_threshold([0.6, 0.7, 0.99], [False, True, True], target=0.95) == pytest.approx(0.61)


def test_evaluation_summary_matches_the_stored_predictions():
    from classifier.evaluate import recyclable_vs_trash, warning_stats
    ev = json.loads(load_json("results/classifier_evaluation.json"))
    test = json.loads(load_json("results/classifier_test.json"))
    assert ev["model_sha256"] == test["model_sha256"]
    assert ev["splits"]["test"]["correct"] == test["correct"] and ev["splits"]["test"]["photos"] == test["n"]
    rows = list(csv.DictReader(load_json("results/classifier_predictions.csv").splitlines()))
    stats = warning_stats([float(r["confidence"]) for r in rows], [r["actual"] == r["predicted"] for r in rows],
                          ev["unsure_warning"]["threshold"])
    assert stats == ev["unsure_warning"]["test"]
    assert recyclable_vs_trash(test["confusion"]) == ev["recyclable_vs_trash_test"]
    assert ev["baselines"]["majority"]["test"]["accuracy"] < ev["baselines"]["colour"]["test"]["accuracy"] \
        < ev["splits"]["test"]["accuracy"]


def test_colour_histogram_baseline_features():
    from classifier.baseline import colour_histograms
    pixels = np.zeros((2, 4, 4, 3), dtype=np.float32)
    pixels[1] = 255.0
    h = colour_histograms(pixels)
    assert h.shape == (2, 512) and np.allclose(h.sum(axis=1), 1)
    assert h[0, 0] == 1 and h[1, 511] == 1
