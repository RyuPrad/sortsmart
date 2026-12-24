"""The bridge between the HTTP layer and the Lab 4 assistant in assistant/ (router, RAG and LangGraph agent).

    AgentAssistant   the real assistant: loads the index and the router once, then answers through run_turn()
    StubAssistant    canned replies, so the frontend can be built before the assistant is ready (ASSISTANT_MODE=stub)

Both return the same dictionary: {answer, route, confidence, sources, fallback, generated}.
"""
from __future__ import annotations

import logging
import os
import sys

from .config import ROOT, shown_path

ASSISTANT_DIR = ROOT / "assistant"
PLACEHOLDER_KEYS = {"", "your-key-here"}
log = logging.getLogger("sortsmart.assistant")


class AssistantNotReady(RuntimeError):
    """The index, the router or the model credentials are missing."""


class AssistantFailed(RuntimeError):
    """The language model or the embedding service failed while answering."""

    def __init__(self, message: str, rate_limited: bool = False):
        super().__init__(message)
        self.rate_limited = rate_limited


class AgentAssistant:
    mode = "agent"

    def __init__(self, chat_embed_pause: str = "0"):
        if str(ASSISTANT_DIR) not in sys.path:
            sys.path.insert(0, str(ASSISTANT_DIR))
        import agent as agent_module
        import llm
        import rag
        import router as router_module

        if llm.provider() == "gemini" and os.getenv("GEMINI_API_KEY", "").strip() in PLACEHOLDER_KEYS:
            raise AssistantNotReady("GEMINI_API_KEY is not set in .env. Add your own key, or set LLM_PROVIDER=fake "
                                    "for the offline mode.")
        # llm.py waits 40 s between embedding requests to protect the free-tier quota during bulk builds.
        # A chat turn makes two small requests (router + retrieval), so the server uses a short pause instead.
        os.environ["GEMINI_EMBED_PAUSE"] = chat_embed_pause

        folder = router_module.MODELS
        try:
            index = rag.VectorIndex.load(folder / "index")
            router = router_module.Router(folder)
        except FileNotFoundError as exc:
            raise AssistantNotReady(
                f"No index or router in {shown_path(folder)}/. With LLM_PROVIDER={llm.provider()}, run "
                "python assistant/build_index.py and python assistant/router.py train.") from exc
        except (rag.ModelMismatchError, RuntimeError) as exc:
            raise AssistantNotReady(str(exc)) from exc

        self._llm = llm
        self._run_turn = agent_module.run_turn
        self._agent = agent_module.build_agent(index, router)
        self.info = llm.info()

    def reply(self, message: str, session_id: str, last_prediction: dict | None) -> dict:
        try:
            return self._run_turn(self._agent, message, thread_id=session_id, last_prediction=last_prediction)
        except Exception as exc:  # noqa: BLE001  (logged here; the browser only sees a short message)
            log.exception("assistant turn failed")
            raise AssistantFailed("The assistant could not answer.", rate_limited=self._llm.is_unavailable(exc)) from exc


class StubAssistant:
    mode = "stub"
    info = {"provider": "stub", "chat_model": "none", "embedding_model": "none"}

    def reply(self, message: str, session_id: str, last_prediction: dict | None) -> dict:
        photo = f" Your last photo was classified as {last_prediction['label']}." if last_prediction else ""
        return {
            "answer": f"(stub assistant, not a real answer) You asked: \"{message}\"{photo}",
            "route": "sorting_rules",
            "confidence": 1.0,
            "sources": [{"n": 1, "source": "stub.txt", "text": "A stub source, so the page can show citations.",
                         "score": 1.0}],
            "fallback": False,
            "generated": False,
        }


def load_assistant(mode: str, chat_embed_pause: str = "0"):
    if mode == "stub":
        return StubAssistant()
    return AgentAssistant(chat_embed_pause)
