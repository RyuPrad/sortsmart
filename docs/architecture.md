# SortSmart architecture

The browser sends images and questions to the same FastAPI process. Its session ID links the two requests. The image model and the assistant have separate inputs and scores.

```mermaid
flowchart TD
    UI["React · upload and chat"] --> API["FastAPI · validation and session ID"]
    API -->|Photo| M["MobileNetV2"]
    M -->|Label and six scores| S["In-memory prediction store"]
    API -->|Question| G["Pattern guard"]
    G -->|Matched| F["Fixed reply"]
    G -->|Allowed| R["Keras intent router"]
    R -->|Sorting rules| H["FAISS · top three passages"]
    R -->|Photo question| E["Explain last prediction"]
    S --> E
    R -->|Unrelated or uncertain| F
    H --> C["Cited answer"]
    E --> P["Chat provider"]
    C --> P
```

The Vite dev server forwards `/api` to port 8000. The [backend](../backend/main.py) loads the classifier and assistant at startup. Run a single server process for the demo because sessions and LangGraph checkpoints live in that process.

## API

| Endpoint | Input | Response |
| --- | --- | --- |
| `GET /api/health` | None | Readiness of both models, classifier version and chat provider. |
| `POST /api/classify` | Multipart `file` and optional `session_id` | Material, confidence, all six probabilities, uncertainty flag and threshold, model version and session ID. |
| `POST /api/chat` | JSON `message` and optional `session_id` | Answer, route, router confidence, reason, cited passages, search query, fallback and generation flags, and session ID. |

Try these requests in a POSIX shell from the repository root while the backend is running.

```sh
curl http://127.0.0.1:8000/api/health
curl -F 'file=@examples/plastic32.jpg' -F 'session_id=demo' http://127.0.0.1:8000/api/classify
curl -H 'Content-Type: application/json' \
  -d '{"message":"Why did it say plastic?","session_id":"demo"}' http://127.0.0.1:8000/api/chat
```

An omitted ID starts a new session. Reuse the returned ID for a follow-up. The React client creates a new ID for each tab and on **Start over**. Use unique IDs when testing with other people. A session ID associates requests and provides no user authentication. Keep the demo on localhost.

The server accepts JPEG, PNG and WebP files up to 5 MB by default. It applies EXIF orientation, converts to RGB and resizes to 224 × 224. The saved network scales pixels internally. The client shows an uncertainty warning below 0.88 confidence. The API accepts questions of 1 to 1,000 characters.

| HTTP status | Meaning |
| --- | --- |
| 400, 413, 422 | Unreadable image, oversized upload or invalid request. |
| 429, 502 | The provider is busy or an assistant request failed. Classification remains available. |
| 503 | The requested model is unavailable. Check the health endpoint and server logs. |

## Questions and sources

The [LangGraph agent](../assistant/agent.py) checks for common attempts to override its instructions. Matching messages get a fixed reply before embedding. A Keras network trained on [120 labelled examples](../data/router_examples.csv) routes other messages.

- `my_result` uses the last prediction. If there is no prediction, the assistant asks for a photo.
- `sorting_rules` uses FAISS to find the three closest passages in the [source documents](../data/docs/README.md). Follow-up searches can include the last topic. The UI exposes the passages cited by the reply.
- `out_of_scope` returns a fixed refusal or asks for clarification when routing confidence is too low. The assistant leaves these turns out of the history sent to the language model.

The router confidence describes the decision about how to handle a question. The image classifier confidence describes a material prediction. Neither measures the reliability of disposal advice.

The default `fake` provider hashes words locally and uses the bundled offline router. It returns a simulated explanation or points to a matching passage. A passage can include parts of several entries, so the demo avoids presenting its first sentence as a disposal instruction. The API's `generated` flag records whether the reply came from the provider, including the simulator. The UI labels simulated replies separately.

## Live chat

Copy [the settings template](../.env.example) to `.env` at the repository root. Keep credentials on the server. Restart the backend after a change and check [model readiness](http://127.0.0.1:8000/api/health).

**Gemini.** Set `LLM_PROVIDER=gemini` and provide your own `GEMINI_API_KEY` in the private file. The included router and index use `gemini-embedding-001` at 768 dimensions. Set `GEMINI_MODEL` and optionally `GEMINI_FALLBACK_MODEL` to chat models available to your account. Changing only the chat model requires no retraining. Model availability, quotas and charges depend on the provider.

Gemini can receive questions, recent conversation history, retrieved text and the classifier’s label and scores. The server processes the photo locally. Avoid personal information in chat. The health check tests local readiness. It does not contact the provider to validate your key.

**Ollama.** Start a local Ollama server, install the optional Python client with `python -m pip install ollama`, set `LLM_PROVIDER=ollama` and pull the chat and embedding models you specify in `.env`. Build an index and router before starting the backend.

```sh
python assistant/build_index.py
python assistant/router.py train
```

These commands write provider-specific files in `models/assistant/`. They also apply if you change the embedding model or its dimensions. Rebuild just the index when changing the reference documents. Use a separate working copy to preserve the supplied evaluation artifacts.

## Reproduction

- [Image training, data preparation and evaluation](../classifier/README.md)
- [Question router and retrieval results](../EVALUATION.md)
- [Offline tests](../tests) including the trained model, classifier warnings, session isolation and provider error handling
- [Router training](../assistant/router.py), [retrieval validation](../assistant/evaluate_retrieval.py) and [end-to-end evaluation](../scripts/run_eval.py)
