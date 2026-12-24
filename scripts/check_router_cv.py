"""How optimistic is the router's cross-validation? A check, not a training run: nothing is saved in models/.

router.py's cross-validation stops each fold's training early on that fold's own validation messages and then scores
the same messages, so the scored fold also steered training. This script repeats the same 5 folds, hidden sizes and
seed with early stopping on a split carved out of each fold's training part, so the scored fold is never seen.

    python scripts/check_router_cv.py          # uses the provider in .env; embeddings come from the router's cache
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "assistant")]

import numpy as np  # noqa: E402

import router as R  # noqa: E402


def nested_probs(X, y, hidden):
    probs = np.zeros((len(y), len(R.ROUTES)), dtype="float32")
    for tr, va in R.stratified_folds(y):
        inner_tr, inner_stop = R.stratified_split(y[tr])
        model, _ = R.train_router(X[tr][inner_tr], y[tr][inner_tr], X[tr][inner_stop], y[tr][inner_stop], hidden=hidden)
        probs[va] = model.predict(X[va], verbose=0)
    return probs


def main():
    texts, y = R.load_examples(R.ROOT / "data" / "router_examples.csv")
    X = R.embed_cached(texts, R.MODELS / "router_examples_cache.npz")
    meta_threshold = R.Router(R.MODELS).threshold
    print(f"# Router cross-validation check ({R.llm.provider()}, threshold {meta_threshold:.2f})\n")
    print("| Hidden units | Early stopping on the scored fold (router.py) | Early stopping on an inner split |")
    print("|---:|---:|---:|")
    nested = {}
    for h in R.HIDDEN_CANDIDATES:
        same = R.cross_val_probs(X, y, h)
        nested[h] = nested_probs(X, y, h)
        acc = lambda p: np.mean(p.argmax(1) == y)
        print(f"| {h} | {acc(same):.1%} (log loss {R.log_loss(same, y):.3f}) | "
              f"{acc(nested[h]):.1%} (log loss {R.log_loss(nested[h], y):.3f}) |")
    hidden = int(R.Router(R.MODELS).meta["hidden_units"])
    row = R.threshold_table(nested[hidden], y, [meta_threshold])[0]
    print(f"\nSaved settings ({hidden} units, threshold {meta_threshold:.2f}) with the inner split: accuracy "
          f"{row['accuracy']:.1%}, in-scope refused {row['in_scope_refused']}, out-of-scope answered "
          f"{row['out_of_scope_answered']}.")
    fallback = R.ROUTES.index(R.FALLBACK_ROUTE)
    for t, p, label in zip(texts, nested[hidden], y):
        routed = R.ROUTES.index(R.apply_threshold(p, meta_threshold)[0])
        if routed != label:
            kind = "out-of-scope answered" if label == fallback else "in-scope refused" if routed == fallback else "wrong path"
            print(f"- {t!r}: labelled {R.ROUTES[label]}, routed {R.ROUTES[routed]} ({kind}; top {p.max():.2f})")


if __name__ == "__main__":
    main()
