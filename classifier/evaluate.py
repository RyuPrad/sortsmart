"""After training is final, score the saved model using the same prediction path as the app.

Order, so that nothing chosen here can depend on the test set:
    1. check the saved files and the reload references
    2. score the validation set; choose the "unsure" threshold on it (rule below) and save it with the model
    3. score the training set (for the train / validation / test comparison) and the test set, once
    4. score two simple baselines (classifier/baseline.py) on the same splits
    5. write the results and figures in results/
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import NAMES, OUT, RAW, ROOT, SEED, read_rows, verify
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import baseline
from backend.inference import Classifier
from scripts import verify_reload

RESULTS = ROOT / "results"
# The "unsure" warning, decided before the validation set was scored: warn below the lowest threshold at which the
# validation predictions that get no warning are at least 95% correct. A warning costs the user one look at the other
# likely materials; a confident wrong answer can send an item to the wrong bin, so the rule warns generously.
UNSURE_TARGET = 0.95
UNSURE_GRID = tuple(round(t, 2) for t in np.arange(0.50, 0.995, 0.01))
UNSURE_RULE = (f"lowest threshold from {UNSURE_GRID[0]:.2f} to {UNSURE_GRID[-1]:.2f} (step 0.01) at which validation "
               f"predictions with confidence at or above it are at least {UNSURE_TARGET:.0%} correct")
RECYCLABLE = NAMES[:5]                       # usually Blue Bin materials in Toronto; trash usually goes to garbage


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_unsure_threshold(confidence, correct, target=UNSURE_TARGET, grid=UNSURE_GRID) -> float:
    """Lowest threshold t at which the predictions with confidence >= t are at least `target` correct."""
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=bool)
    for t in grid:
        kept = confidence >= t
        if kept.any() and correct[kept].mean() >= target:
            return float(t)
    return float(grid[-1])


def warning_stats(confidence, correct, threshold) -> dict:
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=bool)
    warned = confidence < threshold
    return {"photos": int(len(correct)), "warned": int(warned.sum()), "warned_share": float(warned.mean()),
            "accuracy_warned": float(correct[warned].mean()) if warned.any() else None,
            "accuracy_not_warned": float(correct[~warned].mean()) if (~warned).any() else None,
            "errors": int((~correct).sum()), "errors_warned": int((warned & ~correct).sum())}


def calibration(confidence, correct, bins=10) -> dict:
    """Expected calibration error and a reliability table: does a confidence of 0.8 mean right 8 times in 10?"""
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=bool)
    edges, rows, ece = np.linspace(0, 1, bins + 1), [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (confidence > lo) & (confidence <= hi)
        if m.any():
            gap = abs(correct[m].mean() - confidence[m].mean())
            ece += m.mean() * gap
            rows.append({"bin": f"({lo:.1f}, {hi:.1f}]", "photos": int(m.sum()),
                         "accuracy": float(correct[m].mean()), "mean_confidence": float(confidence[m].mean())})
    return {"ece": float(ece), "bins": rows}


def split_metrics(actual, predicted, probabilities) -> dict:
    y = np.array([NAMES.index(a) for a in actual])
    p = np.clip(np.asarray(probabilities)[np.arange(len(y)), y], 1e-7, 1.0)
    return {"photos": int(len(y)), "correct": int(sum(a == b for a, b in zip(actual, predicted))),
            "accuracy": float(np.mean([a == b for a, b in zip(actual, predicted)])),
            "macro_f1": float(f1_score(actual, predicted, labels=NAMES, average="macro", zero_division=0)),
            "log_loss": float(-np.log(p).mean())}


def recyclable_vs_trash(matrix) -> dict:
    """The six-way confusion matrix seen as two groups. Only a rough view: Toronto's rules depend on the item."""
    m, k = np.asarray(matrix), len(RECYCLABLE)
    return {"recyclable_kept_recyclable": int(m[:k, :k].sum()), "recyclable_called_trash": int(m[:k, k:].sum()),
            "trash_called_recyclable": int(m[k:, :k].sum()), "trash_kept_trash": int(m[k:, k:].sum()),
            "two_group_accuracy": float((m[:k, :k].sum() + m[k:, k:].sum()) / m.sum()),
            "errors_within_recyclable_group": int(m[:k, :k].sum() - np.trace(m[:k, :k])),
            "errors": int(m.sum() - np.trace(m))}


def score(cls, rows, label):
    """Every photo through the app's own prediction path; also keeps the 224 x 224 input for the baselines."""
    out, hists = [], []
    for i, (fname, actual, _) in enumerate(rows, 1):
        data = (RAW / fname).read_bytes()
        result = cls.predict(data)
        assert tuple(result["probabilities"]) == NAMES and result["stand_in"] is False
        out.append({"path": fname, "actual": actual, "predicted": result["label"],
                    "confidence": result["confidence"], **result["probabilities"]})
        hists.append(baseline.colour_histograms(cls.to_array(data))[0])
        if i % 200 == 0 or i == len(rows):
            print(f"Scored {label} {i}/{len(rows)}", flush=True)
    return out, np.stack(hists)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_matrix(matrix):
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    fig, ax = plt.subplots(figsize=(8.5, 6.5), layout="constrained")
    colors = LinearSegmentedColormap.from_list("materials", ["#F0F6F3", "#A1D4BD", "#126245"])
    ax.imshow(matrix, cmap=colors)
    names = [name.capitalize() for name in NAMES]
    ax.set(xticks=np.arange(6), xticklabels=names, yticks=np.arange(6), yticklabels=names)
    ax.set_xlabel("Predicted material", labelpad=10)
    ax.set_ylabel("Actual material", labelpad=10)
    ax.set_title(f"SortSmart  /  {int(matrix.sum())} held-out photos", weight="bold", loc="left", pad=16)
    for (i, j), count in np.ndenumerate(matrix):
        color = "white" if count > matrix.max() * .69 else "#17324d"
        ax.text(j, i, str(count), ha="center", va="center", color=color, size=13,
                weight="bold" if i == j else "normal")
    ax.spines[:].set_visible(False)
    fig.savefig(RESULTS / "classifier_confusion.png", dpi=170)
    plt.close(fig)


def plot_learning_curves(training, train_scores=None):
    """Validation loss, accuracy and macro F1 for every epoch of both stages, from classifier_training.json, and the
    saved model's scores on its own training photos (no augmentation, no dropout) as a horizontal reference."""
    plt = _plt()
    history = training["history"]
    x = np.arange(1, len(history) + 1)
    switch = sum(h["stage"] == "head" for h in history) + 0.5
    chosen = next(i for i, h in enumerate(history, 1)
                  if (h["stage"], h["epoch"]) == (training["selected"]["stage"], training["selected"]["epoch"]))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    left.plot(x, [h["val_loss"] for h in history], "o-", color="#126245", label="validation loss")
    if all("train_loss" in h for h in history):
        left.plot(x, [h["train_loss"] for h in history], "o--", color="#C2410C",
                  label="training loss (weighted, augmented, dropout on)")
    if train_scores:
        left.axhline(train_scores["log_loss"], color="#C2410C", ls="-.", lw=1.2,
                     label=f"saved model on training photos ({train_scores['log_loss']:.3f})")
    left.set(xlabel="epoch (both stages)", ylabel="cross-entropy", title="Loss")
    right.plot(x, [h["val_accuracy"] for h in history], "o-", color="#126245", label="validation accuracy")
    right.plot(x, [h["val_macro_f1"] for h in history], "s-", color="#2563EB", label="validation macro F1")
    if train_scores:
        right.axhline(train_scores["accuracy"], color="#C2410C", ls="-.", lw=1.2,
                      label=f"saved model on training photos ({train_scores['accuracy']:.1%} accuracy)")
    right.set(xlabel="epoch (both stages)", title="Validation accuracy and macro F1")
    for ax in (left, right):
        ax.axvline(switch, color="#94A3B8", ls=":", lw=1.2)
        ax.axvline(chosen, color="#126245", ls="--", lw=1)
        ax.text(switch - 0.3, 0.62, "head only", ha="right", va="center", transform=ax.get_xaxis_transform(),
                color="#55708a", size=8)
        ax.text(switch + 0.3, 0.62, "fine-tuning", ha="left", va="center", transform=ax.get_xaxis_transform(),
                color="#55708a", size=8)
        ax.legend(loc="center left", fontsize=8, frameon=False)
        ax.grid(alpha=0.25)
    if not all("train_loss" in h for h in history):
        fig.suptitle("Selected model: dashed green line. This run recorded only the last batch's training loss, so no "
                     "training-loss curve is drawn (see MODEL_CARD.md).", size=9, color="#55708a")
    fig.savefig(RESULTS / "classifier_learning_curves.png", dpi=150)
    plt.close(fig)


def write_report(ev):
    s, b, w = ev["splits"], ev["baselines"], ev["unsure_warning"]
    lines = ["# Classifier evaluation (written by classifier/evaluate.py)", "",
             "| Model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |",
             "|---|---:|---:|---:|---:|",
             f"| Always \"{b['majority']['predicts']}\" (most common training class) | "
             f"{b['majority']['validation']['accuracy']:.1%} | {b['majority']['validation']['macro_f1']:.3f} | "
             f"{b['majority']['test']['accuracy']:.1%} | {b['majority']['test']['macro_f1']:.3f} |",
             f"| Colour histogram + logistic regression (C = {b['colour']['C']:g}, chosen on validation) | "
             f"{b['colour']['validation']['accuracy']:.1%} | {b['colour']['validation']['macro_f1']:.3f} | "
             f"{b['colour']['test']['accuracy']:.1%} | {b['colour']['test']['macro_f1']:.3f} |",
             f"| MobileNetV2, frozen backbone, head only (best head epoch) | "
             f"{ev['head_only_validation']['val_accuracy']:.1%} | {ev['head_only_validation']['val_macro_f1']:.3f} | "
             "not scored | not scored |",
             f"| **MobileNetV2, fine-tuned (saved model)** | {s['validation']['accuracy']:.1%} | "
             f"{s['validation']['macro_f1']:.3f} | **{s['test']['accuracy']:.1%}** | **{s['test']['macro_f1']:.3f}** |",
             "", "| Saved model on | Photos | Accuracy | Macro F1 | Log loss |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {k} | {v['photos']} | {v['accuracy']:.1%} | {v['macro_f1']:.3f} | {v['log_loss']:.3f} |"
              for k, v in s.items()]
    lines += ["", f"Unsure warning: below **{w['threshold']:.2f}** ({w['rule']}).", "",
              "| Set | Photos warned | Accuracy when warned | Accuracy when not warned | Errors that got a warning |",
              "|---|---:|---:|---:|---:|"]
    for part in ("validation", "test"):
        v = w[part]
        lines.append(f"| {part} | {v['warned']} of {v['photos']} ({v['warned_share']:.0%}) | "
                     f"{v['accuracy_warned']:.1%} | {v['accuracy_not_warned']:.1%} | {v['errors_warned']} of {v['errors']} |")
    c, g = ev["calibration"], ev["recyclable_vs_trash_test"]
    lines += ["", f"Expected calibration error (10 bins): validation {c['validation']['ece']:.3f}, "
              f"test {c['test']['ece']:.3f}.", "",
              f"Recyclable materials vs trash on the test set: {g['two_group_accuracy']:.1%} on the right side; "
              f"{g['errors_within_recyclable_group']} of {g['errors']} errors stay among the five recyclable "
              f"materials; {g['trash_called_recyclable']} trash photos were called recyclable and "
              f"{g['recyclable_called_trash']} recyclable photos were called trash."]
    (RESULTS / "classifier_evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    models = ROOT / "models"
    meta_path = models / "classifier_meta.json"
    meta = json.loads(meta_path.read_text())
    train = json.loads((RESULTS / "classifier_training.json").read_text())
    assert meta["model_sha256"] == sha(models / "waste_classifier.keras")
    assert meta["best"] == train["selected"] and meta["seed"] == train["seed"] == SEED
    assert meta["stand_in"] is False and tuple(meta["class_names"]) == NAMES
    splits = {name: read_rows(name) for name in ("train", "validation", "test")}
    verify(splits)
    for name in ("train", "validation"):
        assert sha(OUT / (name + ".csv")) == train["manifest_sha256"][name]
    os.environ["CLASSIFIER_DIR"] = "models"
    refs = meta["reference_predictions"]
    probes = [RAW / row[0] for row in splits["train"] if Path(row[0]).name in refs]
    assert len(probes) == len(refs) == 12
    verify_reload.main([str(p) for p in probes])
    reload = json.loads((RESULTS / "reload_verification.json").read_text())
    assert not reload["stand_in"] and reload["all_probabilities_valid"]
    assert reload["max_diff_vs_reference"] <= 0.0001
    cls = Classifier.load(models)

    # 2. validation: the unsure threshold is chosen here, before the test set is scored
    preds, hists = {}, {}
    preds["validation"], hists["validation"] = score(cls, splits["validation"], "validation")
    val_conf = [r["confidence"] for r in preds["validation"]]
    val_ok = [r["actual"] == r["predicted"] for r in preds["validation"]]
    threshold = choose_unsure_threshold(val_conf, val_ok)
    meta["low_confidence_threshold"] = threshold
    meta["low_confidence_rule"] = UNSURE_RULE
    meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Unsure threshold chosen on validation: {threshold:.2f}")

    # 3. training and test sets
    for part in ("train", "test"):
        preds[part], hists[part] = score(cls, splits[part], part)
    rows = preds["test"]
    actual = [r["actual"] for r in rows]
    predicted = [r["predicted"] for r in rows]
    cm = confusion_matrix(actual, predicted, labels=NAMES)
    report = classification_report(actual, predicted, labels=NAMES, output_dict=True, zero_division=0)
    assert int(cm.sum()) == len(rows)
    evidence = dict(model_sha256=meta["model_sha256"], test_sha256=sha(OUT / "test.csv"), names=NAMES,
                    n=len(rows), correct=int(cm.trace()), accuracy=report["accuracy"],
                    macro_f1=report["macro avg"]["f1-score"], per_class={n: report[n] for n in NAMES},
                    confusion=cm.tolist())

    # 4. baselines on the same splits
    labels = {part: np.array([NAMES.index(r[1]) for r in splits[part]]) for part in splits}
    baselines = baseline.run(hists, labels)

    conf = {part: [r["confidence"] for r in preds[part]] for part in preds}
    ok = {part: [r["actual"] == r["predicted"] for r in preds[part]] for part in preds}
    head = max((h for h in train["history"] if h["stage"] == "head"), key=lambda r: (r["val_macro_f1"], -r["val_loss"]))
    evaluation = {
        "model_sha256": meta["model_sha256"],
        "splits": {part: split_metrics([r["actual"] for r in preds[part]], [r["predicted"] for r in preds[part]],
                                       [[r[n] for n in NAMES] for r in preds[part]])
                   for part in ("train", "validation", "test")},
        "baselines": baselines,
        "head_only_validation": {k: head[k] for k in ("epoch", "val_accuracy", "val_macro_f1", "val_loss")},
        "unsure_warning": {"threshold": threshold, "rule": UNSURE_RULE,
                           "validation": warning_stats(conf["validation"], ok["validation"], threshold),
                           "test": warning_stats(conf["test"], ok["test"], threshold)},
        "calibration": {part: calibration(conf[part], ok[part]) for part in ("validation", "test")},
        "recyclable_vs_trash_test": recyclable_vs_trash(cm),
    }

    # 5. results
    write_csv(RESULTS / "classifier_predictions.csv", rows)
    write_csv(RESULTS / "classifier_validation_predictions.csv", preds["validation"])
    (RESULTS / "classifier_test.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")
    (RESULTS / "classifier_evaluation.json").write_text(json.dumps(evaluation, indent=2, allow_nan=False) + "\n",
                                                         encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    write_report(evaluation)
    plot_matrix(cm)
    plot_learning_curves(train, evaluation["splits"]["train"])


if __name__ == "__main__":
    main()
