"""The Keras router (WP5): labelled data, splits, threshold choice, parameter count, save and reload. Offline."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest

import llm
import router
from router import ROUTES, ROOT


def test_router_data_meets_the_lab_brief():
    texts, y = router.load_examples(ROOT / "data" / "router_examples.csv")
    test_texts, y_test = router.load_examples(ROOT / "data" / "router_test.csv")
    assert router.check_dataset(texts, y, test_texts, y_test) == []


def test_check_dataset_finds_leaks_and_small_routes():
    texts, y = ["Where do cans go?", "Why glass?"], np.array([0, 1])
    problems = router.check_dataset(texts, y, ["where do CANS go"], np.array([0]))
    assert any("also in the examples" in p for p in problems)
    assert any("out_of_scope: 0 training examples" in p for p in problems)


def test_folds_cover_every_example_once_with_routes_spread():
    y = np.repeat([0, 1, 2], 40)
    folds = router.stratified_folds(y, k=5)
    seen = np.concatenate([va for _, va in folds])
    assert sorted(seen.tolist()) == list(range(len(y)))
    for tr, va in folds:
        assert not set(tr) & set(va)
        assert np.bincount(y[va]).tolist() == [8, 8, 8]


def test_parameter_count_by_hand_matches_keras():
    assert router.params_by_hand(768, 64) == 768 * 64 + 64 + 64 * 3 + 3 == 49_411
    for hidden in (32, 64):
        assert router.build_router(768, hidden=hidden).count_params() == router.params_by_hand(768, hidden)


def test_threshold_falls_back_and_ties_go_to_the_careful_side():
    assert router.apply_threshold(np.array([0.5, 0.3, 0.2]), 0.6) == ("out_of_scope", 0.5)
    assert router.apply_threshold(np.array([0.1, 0.8, 0.1]), 0.6)[0] == "my_result"
    probs = np.array([[0.9, 0.05, 0.05], [0.1, 0.85, 0.05], [0.4, 0.35, 0.25]])
    y = np.array([0, 1, 2])
    rows = router.threshold_table(probs, y, thresholds=(0.3, 0.5, 0.8, 0.95))
    assert [r["correct"] for r in rows] == [2, 3, 3, 1]
    assert rows[0]["out_of_scope_answered"] == 1 and rows[3]["in_scope_refused"] == 2
    assert router.choose_threshold(rows) == 0.8


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["text", "route"]); w.writerows(rows)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A small offline training run through the real train_and_report() (fake embeddings, one hidden size)."""
    tmp = tmp_path_factory.mktemp("router")
    words = {"sorting_rules": ["bin", "recycle", "garbage", "green bin", "blue bin"],
             "my_result": ["confidence", "prediction", "classifier", "probability", "result"],
             "out_of_scope": ["weather", "joke", "essay", "movie", "recipe"]}
    rows = [(f"question {i} about {w} number {j}", r) for r, ws in words.items() for i, w in enumerate(ws)
            for j in range(2)]
    test_rows = [(f"another {w} message", r) for r, ws in words.items() for w in ws[:2]]
    _write(tmp / "examples.csv", rows); _write(tmp / "test.csv", test_rows)
    report = router.train_and_report(tmp / "examples.csv", tmp / "test.csv", models=tmp / "models",
                                     results=tmp / "results", hidden_candidates=(8,), strict=False)
    return tmp, report


def test_training_saves_router_metadata_and_report(trained):
    tmp, report = trained
    meta = json.loads((tmp / "models" / "router_meta.json").read_text(encoding="utf-8"))
    assert meta["routes"] == ROUTES and meta["input_dim"] == llm.EMBED_DIM
    assert meta["embedding_model"] == llm.embedding_model_name()
    assert meta["threshold"] == report["threshold"] and meta["hidden_units"] == 8
    assert report["parameters_by_hand"] == report["parameters_keras"] and report["reload_same"]
    assert (tmp / "results" / "router_fake.md").exists() and (tmp / "results" / "router_fake.json").exists()
    assert set(report["test_accuracy"]) == {"mlp", "baseline", "mlp_threshold"}


def test_saved_router_reloads_and_classifies(trained):
    tmp, _ = trained
    r = router.Router(tmp / "models")
    c = r.classify("Which blue bin for this?")
    assert c["route"] in ROUTES and 0 <= c["confidence"] <= 1
    assert set(c["probabilities"]) == set(ROUTES) and abs(sum(c["probabilities"].values()) - 1) < 1e-4
    assert c["below_threshold"] == (c["confidence"] < r.threshold)
    assert r.route("Which blue bin for this?") == (c["route"], c["confidence"])


def test_reload_refuses_vectors_from_another_embedding_model(trained, tmp_path):
    tmp, _ = trained
    folder = tmp_path / "other"; folder.mkdir()
    (folder / "router.keras").write_bytes((tmp / "models" / "router.keras").read_bytes())
    meta = json.loads((tmp / "models" / "router_meta.json").read_text(encoding="utf-8"))
    (folder / "router_meta.json").write_text(json.dumps({**meta, "embedding_model": "gemini:x:768"}))
    with pytest.raises(RuntimeError, match="Retrain"):
        router.Router(folder)
