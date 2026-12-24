"""Build (or rebuild) the vector index from every .txt file in data/docs/.

Reused from the COMP 258 Week 12 lecture code (Fall 2026); SortSmart changes: the folders.

    python assistant/build_index.py

Run it again whenever the documents change or you switch the embedding provider in .env.
The index is saved in models/assistant/<provider>/index, so the fake (offline) and Gemini indexes live side by side.
"""
from pathlib import Path

import llm
import rag

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "models" / "assistant" / llm.provider() / "index"

if __name__ == "__main__":
    docs = rag.load_documents(ROOT / "data" / "docs")
    if not docs:
        raise SystemExit("No .txt documents in data/docs/. Add the SortSmart sources first.")
    print("documents:", ", ".join(docs), "| embedding model:", llm.embedding_model_name())
    index = rag.VectorIndex.build(docs, size=800, overlap=150)
    index.save(INDEX_DIR)
    print(f"saved {len(index.chunks)} chunks to {INDEX_DIR.relative_to(ROOT).as_posix()}")
    for hit in index.search("Where do pizza boxes go?", k=3):
        print(f"  [{hit['n']}] score {hit['score']:.3f}  {hit['text'][:70]}...")
