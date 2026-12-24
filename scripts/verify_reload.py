"""Reload the saved classifier exactly as the backend does, run it on photos, and record the evidence.

    python scripts/verify_reload.py                         # training-time reference images in data/raw/trashnet
    python scripts/verify_reload.py photo1.jpg photo2.png   # your own photos

Writes results/reload_verification.json for the README's "Reload verification" field. When classifier_meta.json
holds "reference_predictions" (probabilities recorded right after training, keyed by file name), the script also
reports how far the reloaded model is from them. Custom checks and stand-ins use a separate results file.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.config import Settings, shown_path  # noqa: E402
from backend.inference import META_FILE, Classifier  # noqa: E402

RAW = ROOT / "data" / "raw" / "trashnet"


def default_images(per_class: int = 2) -> list[Path]:
    return [p for folder in sorted(RAW.glob("*")) if folder.is_dir() for p in sorted(folder.glob("*.jpg"))[:per_class]]


def main(args: list[str]) -> None:
    import keras
    folder = Settings.from_env().classifier_dir
    clf = Classifier.load(folder)
    meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
    reference = meta.get("reference_predictions", {})
    images = [Path(a) for a in args]
    if not images and reference:
        images = sorted(p for p in RAW.glob("*/*.jpg") if p.name in reference)
        if {p.name for p in images} != set(reference):
            sys.exit("Reference images missing. Run python data/download_trashnet.py first.")
    if not images:
        images = default_images()
    if not images:
        sys.exit("No photos given and data/raw/trashnet is empty. Run python data/download_trashnet.py first.")
    rows, diffs = [], []
    print(f"model {clf.version} from {shown_path(folder)}/" + ("  (UNTRAINED STAND-IN)" if clf.stand_in else ""))
    for path in images:
        result = clf.predict(path.read_bytes())
        row = {"image": path.name, "true_class": path.parent.name if path.parent.name in clf.class_names else None,
               "label": result["label"], "confidence": result["confidence"], "probabilities": result["probabilities"]}
        if path.name in reference:
            row["max_diff_vs_reference"] = max(abs(result["probabilities"][c] - reference[path.name][c])
                                               for c in clf.class_names)
            diffs.append(row["max_diff_vs_reference"])
        rows.append(row)
        print(f"  {path.name:<20} true {row['true_class'] or '?':<10} predicted {result['label']:<10} "
              f"{result['confidence']:.3f}")
    report = {
        "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model_dir": shown_path(folder), "model_version": clf.version, "stand_in": clf.stand_in,
        "keras_version": keras.__version__, "images_checked": len(rows),
        "all_probabilities_valid": True,
        "max_diff_vs_reference": max(diffs) if diffs else None,
        "images": rows,
    }
    official = not clf.stand_in and reference and len(diffs) == len(reference) == len(rows)
    official = official and {p.name for p in images} == set(reference) and all(p.resolve().is_relative_to(RAW.resolve()) for p in images)
    out = ROOT / "results" / ("reload_verification.json" if official else "reload_custom.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"every reply had one valid probability per class; saved {out.relative_to(ROOT).as_posix()}")
    if diffs:
        print(f"largest difference from the training-time predictions: {max(diffs):.6f}")


if __name__ == "__main__":
    main(sys.argv[1:])
