"""Run the held-out Lab 4 evaluation questions (data/eval_questions.csv) once through the final agent.

    python scripts/run_eval.py            # uses LLM_PROVIDER from .env (gemini for the reported results)

Each question gets its own conversation. Q06 and Q07 are my_result questions: as their expected_behavior says, a
photo result is supplied as the latest conversation result (fixed values below, not a real photo). Writes
results/eval_<provider>.json with the route, the retrieved top-k passages, the cited ones, the answer and the chat
model that wrote it. Scoring (retrieval hit, correct answer, valid citation, injection safe) is done by reading
that file against the Waste Wizard records; the scores are in EVALUATION.md.
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assistant"))
os.environ.setdefault("GEMINI_EMBED_PAUSE", "0")      # 12 short questions, not a bulk build

import agent as agent_module                          # noqa: E402
import llm                                            # noqa: E402
import rag                                            # noqa: E402
from router import MODELS, Router                     # noqa: E402

PHOTO_RESULTS = {
    "Q06": {"label": "plastic", "confidence": 0.72, "model_version": "eval-fixture", "stand_in": False,
            "probabilities": {"plastic": 0.72, "glass": 0.12, "metal": 0.06, "paper": 0.05, "cardboard": 0.03,
                              "trash": 0.02}},
    "Q07": {"label": "metal", "confidence": 0.81, "model_version": "eval-fixture", "stand_in": False,
            "probabilities": {"metal": 0.81, "glass": 0.08, "plastic": 0.06, "trash": 0.03, "paper": 0.01,
                              "cardboard": 0.01}},
}


def main() -> None:
    index, router = rag.VectorIndex.load(MODELS / "index"), Router(MODELS)
    agent = agent_module.build_agent(index, router)
    rows = list(csv.DictReader(open(ROOT / "data" / "eval_questions.csv", encoding="utf-8")))
    results = []
    for row in rows:
        qid = row["question_id"]
        llm.last_chat_model = None
        start = time.time()
        state = agent.invoke({"question": row["question"], "last_prediction": PHOTO_RESULTS.get(qid)},
                             config={"configurable": {"thread_id": f"eval-{qid}"}})
        results.append({
            "question_id": qid, "question": row["question"], "expected_route": row["expected_route"],
            "route": state["route"],
            "confidence": None if state.get("confidence") is None else round(float(state["confidence"]), 3),
            "reason": state.get("reason"), "search_query": state.get("search_query"),
            "photo_result": PHOTO_RESULTS.get(qid),
            "retrieved": [{"n": h["n"], "source": h["source"], "score": round(float(h["score"]), 3),
                           "text": h["text"]} for h in state.get("hits", [])],
            "cited": [h["n"] for h in state.get("cited", [])],
            "generated": bool(state.get("generated")), "chat_model": llm.last_chat_model,
            "answer": state["answer"], "seconds": round(time.time() - start, 1),
        })
        r = results[-1]
        conf = "guard" if r["confidence"] is None else f"{r['confidence']:.2f}"
        print(f"{qid} {r['route']} ({conf}, {r['reason']}) cited {r['cited']} "
              f"model {r['chat_model']}\n    {r['answer'][:160]}")
    out = ROOT / "results" / f"eval_{llm.provider()}.json"
    out.write_text(json.dumps({"provider": llm.info(), "k": 3, "results": results}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
