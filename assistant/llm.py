"""llm.py: one small layer between our code and the language models.

Reused from the COMP 258 Week 13 lecture code (Fall 2026); SortSmart changes: the default system text and
the fake answer wording.

Everything else in the project calls only two functions:

    generate(prompt, system=..., history=..., schema=None)  -> str   a chat model writes an answer
                                                  (schema: structured JSON output, new in Week 13)
    embed(texts, task="document" | "query")     -> (n, 768) array an embedding model turns texts into unit vectors

Which models answer is decided by the .env file:

    LLM_PROVIDER=gemini   Google Gemini API: Interactions API for text, embed_content for vectors (needs GEMINI_API_KEY)
    LLM_PROVIDER=ollama   a local model served by Ollama (no key; run `ollama pull gemma4:e4b` and `ollama pull embeddinggemma`)
    LLM_PROVIDER=fake     deterministic stand-ins, for tests and for working offline (answers are not real)

Vectors from different embedding models cannot be compared. embedding_model_name() tells the index and the
router which model made their vectors, so they can refuse to load when .env selects a different one.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time

import numpy as np

from pathlib import Path
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"   # the project's .env, next to .env.example
try:                                   # python-dotenv reads .env into the environment
    from dotenv import load_dotenv
    load_dotenv(ENV_FILE)
except ImportError:                    # no python-dotenv: read simple KEY=value lines ourselves
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.split(" #")[0].strip().strip('"').strip("'"))

EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))
DEFAULT_SYSTEM = "You are SortSmart, a helpful, concise assistant for sorting household waste in Toronto."


def provider() -> str:
    return os.getenv("LLM_PROVIDER", "fake").strip().lower()


def chat_model_name() -> str:
    p = provider()
    if p == "gemini":
        return os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
    if p == "ollama":
        return os.getenv("OLLAMA_MODEL", "gemma4:e4b")
    return "fake-chat"


def fallback_chat_model_name() -> str:
    """The Gemini model that answers when the main one stays busy (429 or 503). Empty: no fallback."""
    if provider() != "gemini":
        return ""
    backup = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()
    return "" if backup == chat_model_name() else backup


def embedding_model_name() -> str:
    """For example 'gemini:gemini-embedding-001:768'. Saved next to every index and router."""
    p = provider()
    if p == "gemini":
        return f"gemini:{os.getenv('GEMINI_EMBED_MODEL', 'gemini-embedding-001')}:{EMBED_DIM}"
    if p == "ollama":
        return f"ollama:{os.getenv('OLLAMA_EMBED_MODEL', 'embeddinggemma')}:{EMBED_DIM}"
    if p == "fake":
        return f"fake:hashed-words:{EMBED_DIM}"
    raise ValueError(f"Unknown LLM_PROVIDER {p!r}: use gemini, ollama or fake.")


def info() -> dict:
    return {"provider": provider(), "chat_model": chat_model_name(),
            "fallback_chat_model": fallback_chat_model_name() or None, "embedding_model": embedding_model_name()}


# ------------------------------------------------------------------ retry with exponential backoff (HTTP 429 and 503)
def _status(exc: Exception):
    return getattr(exc, "code", None) or getattr(exc, "status_code", None)


def _is_rate_limit(exc: Exception) -> bool:
    """HTTP 429: our own quota is used up for now."""
    text = str(exc)
    return _status(exc) == 429 or "429" in text or "RESOURCE_EXHAUSTED" in text


def _is_overloaded(exc: Exception) -> bool:
    """HTTP 503: Google's servers for this model are overloaded ("high demand"); nothing wrong on our side."""
    text = str(exc)
    return _status(exc) == 503 or "503" in text or "UNAVAILABLE" in text or "high demand" in text.lower()


def _is_daily_quota(exc: Exception) -> bool:
    """A 429 for a per-day limit (gemini-4-hydrogen free tier: 20 requests per day): waiting seconds cannot help."""
    return _is_rate_limit(exc) and "per day" in str(exc).lower()


def _is_timeout(exc: Exception) -> bool:
    """No answer within GEMINI_TIMEOUT seconds (google-genai raises APITimeoutError)."""
    return isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__ or "timed out" in str(exc).lower()


def is_busy(exc: Exception) -> bool:
    """A temporary error worth waiting for: rate limit (429) or overloaded model (503)."""
    return _is_rate_limit(exc) or _is_overloaded(exc)


def is_unavailable(exc: Exception) -> bool:
    """The model cannot answer right now: busy (429 or 503) or too slow (timeout). Another model may still answer."""
    return is_busy(exc) or _is_timeout(exc)


def with_retry(fn, tries: int = 4, first_wait: float = 1.0):
    """Call fn(); on a 429 or 503 wait 1, 2, 4 ... seconds (plus a little randomness) and try again.
    A daily quota or a timeout is raised at once: waiting a few seconds would not help."""
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:                       # noqa: BLE001  (we re-raise anything that is not 429 or 503)
            if not is_busy(exc) or _is_daily_quota(exc) or attempt == tries - 1:
                raise
            why = "rate limited (429)" if _is_rate_limit(exc) else "model overloaded (503)"
            wait = first_wait * 2 ** attempt + random.uniform(0, 0.5)
            print(f"[llm] {why}; waiting {wait:.1f} s before retry {attempt + 2} of {tries}")
            time.sleep(wait)


# ------------------------------------------------------------------ Gemini
_gemini_client = None


def _gemini():
    global _gemini_client
    if _gemini_client is None:
        if os.getenv("GEMINI_API_KEY", "").strip() in {"", "your-key-here"}:
            raise RuntimeError("Set GEMINI_API_KEY in the project .env file or use LLM_PROVIDER=fake.")
        from google import genai           # package: google-genai (the old google-generativeai is retired)
        _gemini_client = genai.Client(http_options=_http_options())   # reads GEMINI_API_KEY from the environment
    return _gemini_client


def _http_options():
    """Turn off the library's own retries: with_retry() is our only retry layer. The library's retries follow
    Google's Retry-After header, so on a used-up daily quota one call could wait for hours."""
    from google.genai import types
    return types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1))


def chat_timeout() -> float | None:
    """Seconds to wait for one chat answer (GEMINI_TIMEOUT, default 30); 0 or empty means no limit."""
    value = os.getenv("GEMINI_TIMEOUT", "30").strip()
    return float(value) if value and float(value) > 0 else None


def _transcript(prompt: str, history: list[dict] | None) -> str:
    """Earlier turns written into the input, so both providers see the same conversation."""
    if not history:
        return prompt
    lines = ["Earlier conversation:"]
    for turn in history:
        who = "User" if turn["role"] == "user" else "Assistant"
        lines.append(f"{who}: {turn['content']}")
    return "\n".join(lines) + f"\n\nNew message:\n{prompt}"


last_chat_model: str | None = None      # which model wrote the latest answer (the main one or the fallback)


def _gemini_generate(prompt, system, history, temperature, schema=None):
    """Ask the main model; if it is still busy (429 or 503) after the retries, has used up its daily quota, or
    gives no answer within GEMINI_TIMEOUT seconds, ask the fallback model once."""
    global last_chat_model
    main, backup = chat_model_name(), fallback_chat_model_name()
    try:
        answer = _gemini_ask(main, prompt, system, history, temperature, schema)
        last_chat_model = main
    except Exception as exc:                           # noqa: BLE001  (re-raised unless the fallback can help)
        if not backup or not is_unavailable(exc):
            raise
        why = ("gave no answer within the time limit" if _is_timeout(exc) else
               "has used up its daily quota" if _is_daily_quota(exc) else "is still busy after retries")
        print(f"[llm] {main} {why}; answering with the fallback model {backup}")
        answer = _gemini_ask(backup, prompt, system, history, temperature, schema)
        last_chat_model = backup
    return answer


def _gemini_ask(model, prompt, system, history, temperature, schema=None):
    kwargs = {"model": model, "input": _transcript(prompt, history), "system_instruction": system}
    if schema is not None:                             # structured output: the reply must match this JSON schema
        kwargs["response_format"] = {"type": "text", "mime_type": "application/json", "schema": schema}
    config = {}
    thinking = os.getenv("GEMINI_THINKING_LEVEL", "low").strip()
    if thinking:
        config["thinking_level"] = thinking            # low, medium, high (Gemini 4 Hydrogen also: xhigh)
    if temperature is not None and not model.startswith("gemini-4"):
        config["temperature"] = temperature            # Gemini 4 models keep their own sampling settings
    if config:
        kwargs["generation_config"] = config
    timeout = chat_timeout()                           # a wall-clock limit for the whole call
    interaction = with_retry(lambda: _gemini().interactions.create(**kwargs, timeout=timeout))
    return interaction.output_text


_last_embed = 0.0                      # time of the last embedding request


def _gemini_embed(texts, task):
    from google.genai import types
    task_type = {"document": "RETRIEVAL_DOCUMENT", "query": "RETRIEVAL_QUERY",
                 "classification": "CLASSIFICATION"}.get(task, "SEMANTIC_SIMILARITY")
    model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    vectors = []
    size = int(os.getenv("GEMINI_EMBED_BATCH", "40"))  # texts per request; the free tier counts every text in its quota
    global _last_embed
    gap = float(os.getenv("GEMINI_EMBED_PAUSE", "40"))  # seconds between requests: at most 60 texts per minute
    for start in range(0, len(texts), size):
        batch = texts[start:start + size]
        wait = _last_embed + gap - time.time()
        if wait > 0:
            print(f"[llm] pausing {wait:.0f} s to stay under the free-tier limit of 100 embedded texts per minute")
            time.sleep(wait)
        result = with_retry(lambda: _gemini().models.embed_content(
            model=model, contents=batch,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM)),
            tries=6, first_wait=15)                    # waits 15, 30, 60, 120, 240 s: per-minute quotas need minutes, not seconds
        _last_embed = time.time()
        vectors.extend(e.values for e in result.embeddings)
    return np.asarray(vectors, dtype="float32")


# ------------------------------------------------------------------ Ollama
def _ollama():
    try:
        import ollama
    except ImportError as exc:
        raise RuntimeError("The ollama package is missing: pip install ollama") from exc
    return ollama


def _ollama_call(fn):
    try:
        return fn()
    except Exception as exc:                           # noqa: BLE001
        if not (isinstance(exc, ConnectionError) or "connect" in str(exc).lower()):
            raise
        raise RuntimeError("Cannot reach Ollama on http://localhost:11434. Start the Ollama app (or run "
                           "`ollama serve`) and pull the models: ollama pull gemma4:e4b, ollama pull embeddinggemma.") from exc


def _ollama_generate(prompt, system, history, temperature, schema=None):
    messages = [{"role": "system", "content": system}] + list(history or []) + [{"role": "user", "content": prompt}]
    options = {} if temperature is None else {"temperature": temperature}
    extra = {} if schema is None else {"format": schema}   # Ollama structured output: pass the JSON schema as format
    reply = _ollama_call(lambda: _ollama().chat(model=chat_model_name(), messages=messages, options=options, **extra))
    return reply.message.content


# EmbeddingGemma was trained with these prefixes (see its model card)
_OLLAMA_PREFIX = {"query": "task: search result | query: ", "document": "title: none | text: ",
                  "classification": "task: classification | query: "}


def _ollama_embed(texts, task):
    prefix = _OLLAMA_PREFIX.get(task, "task: sentence similarity | query: ")
    model = os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma")
    result = _ollama_call(lambda: _ollama().embed(model=model, input=[prefix + t for t in texts]))
    return np.asarray(result.embeddings, dtype="float32")[:, :EMBED_DIM]


# ------------------------------------------------------------------ fake provider (offline, deterministic)
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("a an the of to in on for and or is are do does did i my me you your can what how when where who "
            "which will with be it this that if at by as from".split())


def _fake_embed(texts, task):
    """Hashed bag of words: texts sharing words get similar vectors. Good enough for tests, not for meaning."""
    out = np.zeros((len(texts), EMBED_DIM), dtype="float32")
    for i, text in enumerate(texts):
        words = [w.rstrip("s") for w in _WORD.findall(text.lower()) if w not in _STOP] or ["empty"]
        for w in words:
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            out[i, h % EMBED_DIM] += 1.0 if (h >> 20) % 2 else -1.0
    return out


def _fake_generate(prompt, system, history, temperature, schema=None):
    if schema is not None:                             # fake extraction: numbers in the message, in schema order
        text = re.sub(r"(?i)machine\s*#?\d+", "", prompt.split("Message:")[-1])
        props = schema.get("properties", {})
        nums = [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", text)]
        out, k = {}, 0
        for name, spec in props.items():
            if spec.get("type") == "string" or "enum" in spec:          # a word field, such as type: L, M or H
                m = re.search(rf"(?i)\b{name}\s*:?\s*([A-Za-z]+)", text)
                out[name] = m.group(1) if m else None
            else:
                out[name] = nums[k] if k < len(nums) else None; k += 1
        return json.dumps(out)
    # Chunks can start in the middle of a different item's disposal instructions.
    # Demonstrate retrieval without treating an arbitrary fragment as advice.
    if "\n<context>\n[1] " in prompt:
        return ("Open source [1] to read the closest passage. It may cover several items. "
                "Check the entry for your exact item in Toronto's current Waste Wizard.")
    match = re.match(r"Predicted material: (\w+) ", prompt)
    if match:
        result = f"The classifier ranked {match.group(1)} highest among six materials. "
        if "marked this result as unsure" in prompt.split("\n\n", 1)[0]:
            return result + "Its score fell below the warning threshold. Try a clearer photo of one item."
        return result + "The right bin also depends on the specific item and its condition."
    return "Offline demo. Choose Gemini or Ollama for live chat."


# ------------------------------------------------------------------ the two public functions
def generate(prompt: str, system: str = DEFAULT_SYSTEM, history: list[dict] | None = None,
             temperature: float | None = None, schema=None) -> str:
    """Return the model's answer to `prompt`. `history` holds earlier turns as {"role", "content"} dicts.

    schema (Week 13): a Pydantic model class or a JSON schema dict. The reply is then JSON in that shape
    (structured output); check it with YourModel.model_validate_json(reply) before you use it."""
    if schema is not None and hasattr(schema, "model_json_schema"):
        schema = schema.model_json_schema()
    p = provider()
    fn = {"gemini": _gemini_generate, "ollama": _ollama_generate, "fake": _fake_generate}.get(p)
    if fn is None:
        raise ValueError(f"Unknown LLM_PROVIDER {p!r}: use gemini, ollama or fake.")
    return fn(prompt, system, history, temperature, schema).strip()


def embed(texts: list[str], task: str = "document") -> np.ndarray:
    """Embed a list of texts. Returns float32 (n, EMBED_DIM) with every row scaled to length 1."""
    if isinstance(texts, str):
        raise TypeError("embed expects a list of strings; wrap a single text in a list.")
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype="float32")
    p = provider()
    fn = {"gemini": _gemini_embed, "ollama": _ollama_embed, "fake": _fake_embed}.get(p)
    if fn is None:
        raise ValueError(f"Unknown LLM_PROVIDER {p!r}: use gemini, ollama or fake.")
    v = fn(list(texts), task)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return (v / np.maximum(norms, 1e-12)).astype("float32")


if __name__ == "__main__":
    print(info())
    print(generate("In one sentence, what is self-attention?"))
    v = embed(["late penalty", "submitting work after the due date", "weather tomorrow"], task="query")
    print("embeddings", v.shape, "cosine(0,1) =", round(float(v[0] @ v[1]), 3), "cosine(0,2) =", round(float(v[0] @ v[2]), 3))
