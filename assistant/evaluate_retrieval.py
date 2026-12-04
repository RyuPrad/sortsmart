"""WP4 retrieval validation: compare chunking and top-k without generation.

These are development questions, not the final held-out evaluation.
Run from the repository root: python assistant/evaluate_retrieval.py
The active LLM_PROVIDER controls embeddings. No production index is overwritten.
"""
from pathlib import Path
import re

import llm
import rag

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "toronto_waste_wizard.txt"
CONFIGS = [(500, 100), (800, 150)]
KS = (1, 3, 5)

# Question, expected source record ID, required supporting text.
# Labels refer to the selected 2023 Waste Wizard snapshot.
CASES = [
    ("How should I flatten an unwaxed cardboard box for collection?",
     "A0025", "Flatten/break down and place in the Blue Bin"),
    ("Can I put greasy pizza boxes with food stains in recycling?",
     "A1461", "Place this item in the Green Bin"),
    ("How should I dispose of shredded files without scattering the paper?",
     "A0343", "tie the bag closed"),
    ("Which bin takes a broken mirror?",
     "A0586", "before placing in the Garbage Bin"),
    ("Can I recycle an empty plastic water bottle with its cap?",
     "A0205", "with lid on, in the Blue Bin"),
    ("What do I do with used soup cans and their metal lids?",
     "A0074", "Place item in the Blue Bin"),
    ("Where should I take used household batteries?",
     "A1616", "Take batteries to a City Drop-Off Depot"),
    ("Can I throw ceramic tiles out with curbside collection?",
     "A0391", "not collected at curbside"),
]


def normalize(text):
    return " ".join(text.casefold().split())


def supports(hit, item_id, phrase):
    """Require the ID and evidence in the same record fragment, not a neighbor."""
    if hit["source"] != SOURCE:
        return False
    for fragment in re.split(r"\n\s*Item:\s*", hit["text"]):
        marker = f"Waste Wizard ID: {item_id})"
        if marker in fragment:
            after_id = fragment.split(marker, 1)[1]
            if normalize(phrase) in normalize(after_id):
                return True
    return False


def main():
    docs = rag.load_documents(ROOT / "data" / "docs")
    if SOURCE not in docs:
        raise SystemExit(f"Missing {SOURCE}")
    for _, item_id, phrase in CASES:
        if not supports({"source": SOURCE, "text": docs[SOURCE]}, item_id, phrase):
            raise SystemExit(f"Validation label not found in source: {item_id}")

    print("Embedding model:", llm.embedding_model_name())
    print("Validation cases:", len(CASES))
    for size, overlap in CONFIGS:
        index = rag.VectorIndex.build(docs, size=size, overlap=overlap)
        print(f"\nChunk size={size}, overlap={overlap}, chunks={len(index.chunks)}")
        print("Dimensions:", index.vectors.shape[1])
        counts = dict.fromkeys(KS, 0)
        for n, (question, item_id, phrase) in enumerate(CASES, 1):
            hits = index.search(question, k=max(KS))
            rank = next((h["n"] for h in hits if supports(h, item_id, phrase)), None)
            for k in KS:
                counts[k] += int(rank is not None and rank <= k)
            print(f"V{n:02d} {item_id} | evidence rank: {rank or 'miss'} | {question}")
        for k in KS:
            print(f"Hit@{k}: {counts[k]}/{len(CASES)} = {counts[k]/len(CASES):.1%}")


if __name__ == "__main__":
    main()
