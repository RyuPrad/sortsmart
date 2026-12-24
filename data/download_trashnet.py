"""Download TrashNet (Thung and Yang, MIT licence) into data/raw/trashnet/<class>/*.jpg.

    python data/download_trashnet.py

The ZIP is pinned to one commit of github.com/garythung/trashnet and checked with SHA-256, so each run
starts with the same 2,527 photos. Git ignores the full dataset in data/raw/.
"""
from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

COMMIT = "6fa2b878c6c1b4304b91109070ce0edf9279bb31"
URL = f"https://raw.githubusercontent.com/garythung/trashnet/{COMMIT}/data/dataset-resized.zip"
SHA256 = "0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2"
EXPECTED = {"cardboard": 403, "glass": 501, "metal": 410, "paper": 594, "plastic": 482, "trash": 137}
OUT = Path(__file__).resolve().parent / "raw" / "trashnet"


def main() -> None:
    if OUT.exists() and all(len(list((OUT / c).glob("*.jpg"))) == n for c, n in EXPECTED.items()):
        print(f"already there: {OUT}")
        return
    if OUT.exists() and (not OUT.is_dir() or any(OUT.iterdir())):
        sys.exit(f"Found an incomplete dataset at {OUT}. Move that path aside before downloading again.")
    print(f"downloading {URL} (43 MB)")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        data = resp.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        sys.exit(f"SHA-256 mismatch: got {digest}, expected {SHA256}. Not extracting.")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            parts = Path(name).parts
            if len(parts) == 3 and parts[0] == "dataset-resized" and parts[1] in EXPECTED and name.endswith(".jpg"):
                target = OUT / parts[1] / parts[2]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))
    counts = {c: len(list((OUT / c).glob("*.jpg"))) for c in EXPECTED}
    print("images per class:", counts, "total", sum(counts.values()))
    if counts != EXPECTED:
        sys.exit(f"unexpected counts, expected {EXPECTED}")


if __name__ == "__main__":
    main()
