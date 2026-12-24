"""router.py: a small Keras network that decides what to do with each message (Lab 4, Part B; WP5).

Started from the COMP 258 Week 12 lecture code (Fall 2026). SortSmart changes (WP5): the three project routes and
their labelled data, model settings and the confidence threshold chosen on validation data only (5-fold
cross-validation over router_examples.csv), the safe fallback to out_of_scope, the input-size check on reload,
classify() with all route probabilities, and a written report of every run.

    message -> embedding (EMBED_DIM numbers, frozen) -> Dense(hidden, relu) -> Dropout(0.3) -> Dense(3, softmax)
    routes: sorting_rules (answer with RAG), my_result (explain the user's last photo result),
            out_of_scope (fixed refusal, no language-model call)
    if the highest probability is below the threshold, fall back to out_of_scope

Train and evaluate from the repository root (uses the provider that .env selects):

    python assistant/router.py train

Data use, so the held-out test set never influences a choice:
    data/router_examples.csv  5-fold stratified cross-validation -> choose the hidden size and the threshold;
                              then a stratified 80/20 split -> train the final model with early stopping
    data/router_test.csv      used once, at the end: MLP vs nearest-example baseline, confusion matrices

Saved in models/assistant/<provider>/: router.keras and router_meta.json (route order, input size, embedding model,
threshold, settings). Report: results/router_<provider>.md and .json, results/router_<provider>_confusion.png.

Reload the saved router and route new messages:

    python assistant/router.py "Where do pizza boxes go?" "Why did it say glass?"
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np

import llm

ROUTES = ["sorting_rules", "my_result", "out_of_scope"]
FALLBACK_ROUTE = "out_of_scope"
DEFAULT_THRESHOLD = 0.6          # only for apply_threshold() without an argument; the saved router stores its own
SEED = 42
DROPOUT = 0.3
HIDDEN_CANDIDATES = (32, 64, 128)
THRESHOLD_CANDIDATES = tuple(round(t, 2) for t in np.arange(0.30, 0.951, 0.05))
FOLDS = 5
MAX_EPOCHS = 200                 # early stopping (patience 8) normally ends training well before this
EXAMPLES_PER_ROUTE = (30, 50)    # Lab 4 brief: 30 to 50 labelled examples per route
TEST_PER_ROUTE = 10              # and at least 10 unseen test messages per route
ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "assistant" / llm.provider()
RESULTS = ROOT / "results"


# ------------------------------------------------------------------ data
def load_examples(path: str | Path) -> tuple[list[str], np.ndarray]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    unknown = {r["route"] for r in rows} - set(ROUTES)
    if unknown:
        raise ValueError(f"Unknown routes in {path}: {unknown}")
    return [r["text"] for r in rows], np.array([ROUTES.index(r["route"]) for r in rows])


def _normal(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def check_dataset(texts, y, test_texts, y_test) -> list[str]:
    """Problems with the labelled data, as messages (empty list = fine)."""
    problems = []
    for i, route in enumerate(ROUTES):
        n, n_test = int((y == i).sum()), int((y_test == i).sum())
        if not EXAMPLES_PER_ROUTE[0] <= n <= EXAMPLES_PER_ROUTE[1]:
            problems.append(f"{route}: {n} training examples (need {EXAMPLES_PER_ROUTE[0]} to {EXAMPLES_PER_ROUTE[1]})")
        if n_test < TEST_PER_ROUTE:
            problems.append(f"{route}: {n_test} test messages (need at least {TEST_PER_ROUTE})")
    seen = {_normal(t) for t in texts}
    problems += [f"test message also in the examples: {t!r}" for t in test_texts if _normal(t) in seen]
    if len(seen) < len(texts):
        problems.append("router_examples.csv contains duplicate messages")
    return problems


def embed_cached(texts: list[str], cache: str | Path) -> np.ndarray:
    """Embed once and reuse: the cache file is tied to the embedding model and the exact texts."""
    key = hashlib.sha1((llm.embedding_model_name() + "\n" + "\n".join(texts)).encode()).hexdigest()[:16]
    cache = Path(cache); cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        stored = np.load(cache)
        if str(stored["key"]) == key:
            return stored["X"]
    X = llm.embed(texts, task="classification")
    np.savez(cache, X=X, key=key)
    return X


def stratified_split(y: np.ndarray, valid_fraction: float = 0.2, seed: int = SEED):
    """Indices for training and validation with the same mix of routes in both."""
    rng = np.random.default_rng(seed)
    train, valid = [], []
    for label in np.unique(y):
        idx = rng.permutation(np.where(y == label)[0])
        n_valid = max(1, round(len(idx) * valid_fraction))
        valid.extend(idx[:n_valid]); train.extend(idx[n_valid:])
    return np.array(sorted(train)), np.array(sorted(valid))


def stratified_folds(y: np.ndarray, k: int = FOLDS, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """k (train, validation) index pairs; every example is in exactly one validation fold, routes spread evenly."""
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    for label in np.unique(y):
        idx = rng.permutation(np.where(y == label)[0])
        fold_of[idx] = np.arange(len(idx)) % k
    return [(np.where(fold_of != f)[0], np.where(fold_of == f)[0]) for f in range(k)]


# ------------------------------------------------------------------ model
def build_router(input_dim: int = llm.EMBED_DIM, n_routes: int = len(ROUTES), hidden: int = 64,
                 dropout: float = DROPOUT):
    import keras
    from keras import layers
    return keras.Sequential([
        keras.Input(shape=(input_dim,)),
        layers.Dense(hidden, activation="relu"),
        layers.Dropout(dropout),
        layers.Dense(n_routes, activation="softmax"),
    ], name="router")


def params_by_hand(input_dim: int, hidden: int, n_routes: int = len(ROUTES)) -> int:
    """Dense layer = inputs x units weights + units biases. Dropout has no parameters."""
    return (input_dim * hidden + hidden) + (hidden * n_routes + n_routes)


def train_router(X_train, y_train, X_valid, y_valid, hidden: int = 64, epochs: int = MAX_EPOCHS, seed: int = SEED):
    import keras
    keras.utils.set_random_seed(seed)
    model = build_router(X_train.shape[1], hidden=hidden)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    history = model.fit(X_train, y_train, validation_data=(X_valid, y_valid), epochs=epochs, batch_size=16,
                        callbacks=[stop], verbose=0)
    return model, history


def cross_val_probs(X: np.ndarray, y: np.ndarray, hidden: int, k: int = FOLDS, seed: int = SEED) -> np.ndarray:
    """Out-of-fold probabilities: each example is predicted by a model that never saw it in training."""
    probs = np.zeros((len(y), len(ROUTES)), dtype="float32")
    for tr, va in stratified_folds(y, k, seed):
        model, _ = train_router(X[tr], y[tr], X[va], y[va], hidden=hidden, seed=seed)
        probs[va] = model.predict(X[va], verbose=0)
    return probs


def log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0))))


def nearest_example_predict(X_query: np.ndarray, X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Baseline with no training: copy the route of the most similar training message (cosine; rows are unit length)."""
    return y_train[np.argmax(X_query @ X_train.T, axis=1)]


def confusion(y_true, y_pred, n: int = len(ROUTES)) -> np.ndarray:
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


# ------------------------------------------------------------------ threshold and safe fallback
def apply_threshold(probs: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> tuple[str, float]:
    best = int(np.argmax(probs))
    conf = float(probs[best])
    return (ROUTES[best] if conf >= threshold else FALLBACK_ROUTE), conf


def threshold_table(probs: np.ndarray, y: np.ndarray, thresholds=THRESHOLD_CANDIDATES) -> list[dict]:
    """What each threshold would do to these (validation) messages.
    in_scope_refused: a real sorting or photo question that would get the refusal;
    out_of_scope_answered: an out-of-scope message that would reach a language-model path."""
    fallback = ROUTES.index(FALLBACK_ROUTE)
    rows = []
    for t in thresholds:
        final = np.array([ROUTES.index(apply_threshold(p, t)[0]) for p in probs])
        rows.append({"threshold": float(t), "correct": int((final == y).sum()), "accuracy": float(np.mean(final == y)),
                     "sent_to_fallback": int((probs.max(axis=1) < t).sum()),
                     "in_scope_refused": int(((final == fallback) & (y != fallback)).sum()),
                     "out_of_scope_answered": int(((final != fallback) & (y == fallback)).sum())})
    return rows


def choose_threshold(rows: list[dict]) -> float:
    """Highest validation accuracy after the fallback; on a tie, the highest threshold (the more careful one)."""
    best = max(r["accuracy"] for r in rows)
    return max(r["threshold"] for r in rows if r["accuracy"] == best)


# ------------------------------------------------------------------ the saved router
class Router:
    """Loads router.keras and router_meta.json from the provider's model folder and routes messages."""

    def __init__(self, folder: str | Path = MODELS):
        import keras
        folder = Path(folder)
        meta = json.loads((folder / "router_meta.json").read_text(encoding="utf-8"))
        if meta["embedding_model"] != llm.embedding_model_name():
            raise RuntimeError(f"The router was trained on {meta['embedding_model']} vectors, but .env now selects "
                               f"{llm.embedding_model_name()}. Retrain it: python assistant/router.py train")
        self.routes, self.threshold, self.meta = meta["routes"], float(meta["threshold"]), meta
        self.model = keras.saving.load_model(folder / "router.keras")
        expected = int(self.model.input_shape[-1])
        if meta.get("input_dim", expected) != expected or expected != llm.EMBED_DIM:
            raise RuntimeError(f"The router expects {expected}-number vectors but EMBED_DIM is {llm.EMBED_DIM}. "
                               "Retrain it: python assistant/router.py train")

    def classify(self, message: str) -> dict:
        """{route (after the threshold), confidence, top_route (before it), below_threshold, probabilities}."""
        x = llm.embed([message], task="classification")
        probs = self.model.predict(x, verbose=0)[0]
        best = int(np.argmax(probs))
        conf = float(probs[best])
        return {"route": self.routes[best] if conf >= self.threshold else FALLBACK_ROUTE, "confidence": conf,
                "top_route": self.routes[best], "below_threshold": conf < self.threshold,
                "probabilities": {r: float(p) for r, p in zip(self.routes, probs)}}

    def route(self, message: str) -> tuple[str, float]:
        c = self.classify(message)
        return c["route"], c["confidence"]


# ------------------------------------------------------------------ training run and report
def _matrix_lines(m) -> list[str]:
    w = max(len(r) for r in ROUTES) + 2
    lines = [" " * w + "".join(f"{r[:12]:>14}" for r in ROUTES) + "   (columns: predicted)"]
    lines += [f"{r:<{w}}" + "".join(f"{v:>14}" for v in row) for r, row in zip(ROUTES, m)]
    return lines


def _md_matrix(m) -> list[str]:
    lines = ["| true \\ predicted | " + " | ".join(ROUTES) + " |", "|---|" + "---:|" * len(ROUTES)]
    lines += [f"| {r} | " + " | ".join(str(v) for v in row) + " |" for r, row in zip(ROUTES, m)]
    return lines


def _save_confusion_png(matrices: dict, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, len(matrices), figsize=(5 * len(matrices), 4.2))
    for ax, (title, m) in zip(np.atleast_1d(axes), matrices.items()):
        ax.imshow(m, cmap="Blues")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(ROUTES)), ROUTES, rotation=20); ax.set_yticks(range(len(ROUTES)), ROUTES)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        for i in range(len(ROUTES)):
            for j in range(len(ROUTES)):
                ax.text(j, i, m[i][j], ha="center", va="center", color="white" if m[i][j] > m.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def train_and_report(examples=ROOT / "data" / "router_examples.csv", test=ROOT / "data" / "router_test.csv",
                     models: Path = MODELS, results: Path = RESULTS, hidden_candidates=HIDDEN_CANDIDATES,
                     strict: bool = True) -> dict:
    out = []                                     # the printed report, also saved as markdown

    def say(line: str = "") -> None:
        print(line); out.append(line)

    texts, y = load_examples(examples)
    test_texts, y_test = load_examples(test)
    problems = check_dataset(texts, y, test_texts, y_test)
    if problems and strict:
        raise SystemExit("Fix the router data first:\n  " + "\n  ".join(problems))
    provider, emb_name = llm.provider(), llm.embedding_model_name()
    say(f"# Router report ({provider})\n")
    say(f"Embedding model `{emb_name}`; examples {len(y)} "
        f"({', '.join(f'{r} {int((y == i).sum())}' for i, r in enumerate(ROUTES))}); held-out test {len(y_test)} "
        f"({', '.join(f'{r} {int((y_test == i).sum())}' for i, r in enumerate(ROUTES))}). Seed {SEED}.")
    X = embed_cached(texts, models / "router_examples_cache.npz")
    X_test = embed_cached(test_texts, models / "router_test_cache.npz")
    input_dim = int(X.shape[1])

    # 1. model settings, on validation data only: 5-fold cross-validation over router_examples.csv
    say(f"\n## 1. Hidden-layer size ({FOLDS}-fold cross-validation on router_examples.csv)\n")
    say("| hidden units | parameters | validation accuracy | validation log loss |")
    say("|---:|---:|---:|---:|")
    cv = {}
    for h in hidden_candidates:
        p = cross_val_probs(X, y, h)
        cv[h] = {"probs": p, "accuracy": float(np.mean(p.argmax(axis=1) == y)), "log_loss": log_loss(p, y)}
        say(f"| {h} | {params_by_hand(input_dim, h):,} | {cv[h]['accuracy']:.1%} | {cv[h]['log_loss']:.3f} |")
    # best accuracy; ties go to the lower log loss, then to the smaller model
    hidden = min(cv, key=lambda h: (-round(cv[h]["accuracy"], 6), round(cv[h]["log_loss"], 3), h))
    say(f"\nChosen: {hidden} hidden units (highest validation accuracy; ties broken by log loss, then size).")

    # 2. threshold, on the same out-of-fold validation probabilities
    rows = threshold_table(cv[hidden]["probs"], y)
    threshold = choose_threshold(rows)
    say(f"\n## 2. Confidence threshold (out-of-fold validation predictions, {len(y)} messages)\n")
    say("| threshold | correct | accuracy | sent to fallback | in-scope refused | out-of-scope answered |")
    say("|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        mark = " **chosen**" if r["threshold"] == threshold else ""
        say(f"| {r['threshold']:.2f}{mark} | {r['correct']} | {r['accuracy']:.1%} | {r['sent_to_fallback']} | "
            f"{r['in_scope_refused']} | {r['out_of_scope_answered']} |")
    say(f"\nChosen threshold {threshold:.2f}: the highest validation accuracy after the fallback; on a tie the "
        "highest threshold, because a refusal costs less than a wrong path.")

    # 3. the final model: stratified 80/20 split, early stopping on the validation part
    import keras
    tr, va = stratified_split(y)
    model, history = train_router(X[tr], y[tr], X[va], y[va], hidden=hidden)
    val_acc = float(np.mean(model.predict(X[va], verbose=0).argmax(axis=1) == y[va]))
    epochs_run = len(history.history["loss"])
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    say(f"\n## 3. Final model\n")
    say(f"Training {len(tr)}, validation {len(va)} (stratified, seed {SEED}); Adam 1e-3, sparse categorical "
        f"cross-entropy, batch 16, at most {MAX_EPOCHS} epochs, early stopping on validation loss (patience 8, best weights "
        f"restored): {epochs_run} epochs run, best epoch {best_epoch}. Validation accuracy {val_acc:.1%}.")
    by_hand, by_keras = params_by_hand(input_dim, hidden), model.count_params()
    say(f"\nParameters by hand: ({input_dim} x {hidden} + {hidden}) + ({hidden} x {len(ROUTES)} + {len(ROUTES)}) = "
        f"{input_dim * hidden + hidden:,} + {hidden * len(ROUTES) + len(ROUTES):,} = {by_hand:,}; "
        f"Keras count_params(): {by_keras:,}.")

    # 4. the held-out test set, used once
    probs = model.predict(X_test, verbose=0)
    mlp_pred = probs.argmax(axis=1)
    base_pred = nearest_example_predict(X_test, X[tr], y[tr])
    final = np.array([ROUTES.index(apply_threshold(p, threshold)[0]) for p in probs])
    acc = {"mlp": float(np.mean(mlp_pred == y_test)), "baseline": float(np.mean(base_pred == y_test)),
           "mlp_threshold": float(np.mean(final == y_test))}
    mats = {"mlp": confusion(y_test, mlp_pred), "baseline": confusion(y_test, base_pred),
            "mlp_threshold": confusion(y_test, final)}
    say(f"\n## 4. Held-out test set ({len(y_test)} messages, not used for any choice)\n")
    say("| Model | Test accuracy |")
    say("|---|---:|")
    say(f"| Keras MLP (argmax) | {acc['mlp']:.1%} ({int((mlp_pred == y_test).sum())}/{len(y_test)}) |")
    say(f"| Nearest-example baseline (cosine, same {len(tr)} training messages) | {acc['baseline']:.1%} "
        f"({int((base_pred == y_test).sum())}/{len(y_test)}) |")
    say(f"| Keras MLP + threshold {threshold:.2f} (what the app does) | {acc['mlp_threshold']:.1%} "
        f"({int((final == y_test).sum())}/{len(y_test)}) |")
    for name, key in [("Keras MLP", "mlp"), ("Nearest-example baseline", "baseline"),
                      (f"Keras MLP + threshold {threshold:.2f}", "mlp_threshold")]:
        say(f"\n{name}:\n")
        for line in _md_matrix(mats[key]):
            say(line)
    say("\nMessages the app routes differently from the label (MLP + threshold):\n")
    wrong = []
    for t, f, true, p in zip(test_texts, final, y_test, probs):
        if f != true:
            detail = ", ".join(f"{r} {v:.2f}" for r, v in zip(ROUTES, p))
            wrong.append({"text": t, "true": ROUTES[true], "routed": ROUTES[f], "probabilities": detail})
            say(f"- {t!r}: routed {ROUTES[f]}, labelled {ROUTES[true]} ({detail})")
    if not wrong:
        say("- none")

    # 5. save, then reload from disk and check the reloaded model gives the same probabilities
    models.mkdir(parents=True, exist_ok=True)
    model.save(models / "router.keras")
    meta = {"routes": ROUTES, "threshold": threshold, "fallback_route": FALLBACK_ROUTE, "input_dim": input_dim,
            "embedding_model": emb_name, "embedding_task": "classification", "hidden_units": hidden,
            "dropout": DROPOUT, "seed": SEED, "trained_on": str(date.today()),
            "n_train": int(len(tr)), "n_valid": int(len(va)), "validation_accuracy": round(val_acc, 4),
            "test_accuracy": round(acc["mlp"], 4), "test_accuracy_with_threshold": round(acc["mlp_threshold"], 4),
            "parameters": by_keras}
    (models / "router_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    reloaded = keras.saving.load_model(models / "router.keras")
    same = bool(np.allclose(reloaded.predict(X_test, verbose=0), probs, atol=1e-6))
    say(f"\n## 5. Saved and reloaded\n")
    shown = (models / 'router.keras').resolve()
    shown = shown.relative_to(ROOT).as_posix() if shown.is_relative_to(ROOT) else shown.name
    say(f"`{shown}` and `router_meta.json`; the reloaded model "
        f"gives the same test probabilities: {same}.")

    print("\nconfusion matrices (rows: true):")
    for key in mats:
        print(key); print("\n".join(_matrix_lines(mats[key])))
    results.mkdir(parents=True, exist_ok=True)
    stem = results / f"router_{provider}"
    stem.with_suffix(".md").write_text("\n".join(out) + "\n", encoding="utf-8")
    report = {"provider": provider, "embedding_model": emb_name, "hidden_candidates": {
                  str(h): {"accuracy": cv[h]["accuracy"], "log_loss": cv[h]["log_loss"]} for h in cv},
              "hidden": hidden, "threshold_table": rows, "threshold": threshold, "validation_accuracy": val_acc,
              "epochs_run": epochs_run, "best_epoch": best_epoch, "parameters_by_hand": by_hand,
              "parameters_keras": by_keras, "test_accuracy": acc,
              "confusion": {k: m.tolist() for k, m in mats.items()}, "misrouted": wrong, "reload_same": same}
    stem.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    _save_confusion_png({f"Keras MLP: {acc['mlp']:.0%}": mats["mlp"],
                         f"Nearest example: {acc['baseline']:.0%}": mats["baseline"],
                         f"MLP + threshold {threshold:.2f}: {acc['mlp_threshold']:.0%}": mats["mlp_threshold"]},
                        Path(f"{stem}_confusion.png"))
    print(f"\nsaved {models / 'router.keras'}\nreport {stem.with_suffix('.md')}")
    return report


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        train_and_report()
    else:
        r = Router()
        print(f"router: {r.meta['embedding_model']}, threshold {r.threshold:.2f}, routes {r.routes}")
        for msg in sys.argv[1:] or ["Where do pizza boxes go?", "Why did it say plastic?", "What's the weather tomorrow?"]:
            c = r.classify(msg)
            probs = ", ".join(f"{k} {v:.2f}" for k, v in c["probabilities"].items())
            print(f"{msg!r} -> {c['route']} (confidence {c['confidence']:.2f}; {probs})")
