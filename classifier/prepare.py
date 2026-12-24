"""Audit TrashNet and write reproducible file lists. No model is loaded here."""
from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "trashnet"
OUT = ROOT / "data" / "splits"
NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
EXPECTED = dict(zip(NAMES, (403, 501, 410, 594, 482, 137)))
SEED = 42
FIELDS = ("path", "label", "pixels_sha256")


def inspect_images(folder=RAW):
    groups = defaultdict(list)
    counts = Counter()
    for name in NAMES:
        for path in sorted((folder / name).glob("*.jpg")):
            with Image.open(io.BytesIO(path.read_bytes())) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                assert rgb.size == (512, 384), path.name
                fingerprint = hashlib.sha256(rgb.tobytes()).hexdigest()
            counts[name] += 1
            groups[fingerprint].append((path.relative_to(folder).as_posix(), name, fingerprint))
    if counts != EXPECTED:
        raise ValueError(f"Unexpected TrashNet counts {counts}. Run data/download_trashnet.py first.")
    return groups


def exclude_duplicates(groups):
    """Conflict: remove every copy. Identical label: keep one, before any split."""
    rows, removed = [], []
    for copies in groups.values():
        if len({row[1] for row in copies}) > 1:
            removed.extend((*row, "conflicting labels") for row in copies)
        else:
            rows.append(copies[0])
            removed.extend((*row, "same label duplicate") for row in copies[1:])
    return rows, removed


def split(rows):
    def partition(items, fraction):
        return train_test_split(items, test_size=fraction, random_state=SEED,
                                stratify=[row[1] for row in items])
    train, rest = partition(rows, 0.30)
    valid, test = partition(rest, 0.5)
    return {"train": sorted(train), "validation": sorted(valid), "test": sorted(test)}


def read_rows(part):
    with (OUT / f"{part}.csv").open(encoding="utf-8", newline="") as f:
        return [(r["path"], r["label"], r["pixels_sha256"]) for r in csv.DictReader(f)]


def verify(parts):
    combined = []
    for part, rows in parts.items():
        assert {row[1] for row in rows} == set(NAMES), part
        assert all(Path(path).parts[0] == name for path, name, _ in rows)
        combined.extend(rows)
    for column in (0, 2):
        assert len({r[column] for r in combined}) == len(combined), "split overlap"


def main():
    groups = inspect_images()
    rows, removed = exclude_duplicates(groups)
    parts = split(rows)
    verify(parts)
    OUT.mkdir(parents=True, exist_ok=True)
    for key, items in {**parts, "excluded": sorted(removed)}.items():
        with (OUT / f"{key}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(FIELDS + (("reason",) if key == "excluded" else ()))
            writer.writerows(items)
        print(key, len(items), dict(Counter(r[1] for r in items)))
    print("Total usable", len(rows), "of", sum(EXPECTED.values()))


if __name__ == "__main__":
    main()
