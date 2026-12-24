"""SortSmart backend: HTTP endpoints around the saved waste classifier and the Lab 4 assistant.

From the repository root:

    uvicorn backend.main:app --port 8000

Endpoints
    GET  /api/health     is the classifier loaded, is the assistant ready, which models answer
    POST /api/classify   multipart form: file=<photo>, session_id=<id>  -> label, confidence, probabilities
    POST /api/chat       {"message": "...", "session_id": "..."}        -> answer, route, confidence, sources

Model loading and inference live in inference.py and assistant_service.py. This file only handles requests:
it checks the input, calls them, and turns their errors into clear HTTP responses without stack traces.
"""
from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from . import assistant_service as svc
from .config import Settings
from .inference import Classifier, ClassifierNotReady, InvalidImage
from .sessions import SESSION_ID_PATTERN, SessionStore

log = logging.getLogger("sortsmart")
MULTIPART_OVERHEAD = 64 * 1024


def new_session_id() -> str:
    """A private session for a client that sent none, so two such clients never share a photo result or a chat.
    The id comes back in the response; send it again to continue the same session."""
    return f"api-{uuid.uuid4().hex}"


class ClassifyResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]
    low_confidence: bool                       # confidence below the threshold chosen on validation photos
    low_confidence_threshold: float | None     # None when the model has no threshold (the stand-in)
    model_version: str
    stand_in: bool
    session_id: str


class ChatRequest(BaseModel):
    message: str = Field(max_length=1000)
    session_id: str = Field(default_factory=new_session_id, pattern=SESSION_ID_PATTERN)

    @field_validator("message")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Type a question first.")
        return value


class Source(BaseModel):
    n: int
    source: str
    text: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    route: str
    confidence: float | None           # the router's confidence; None when the injection guard answered first
    sources: list[Source]
    fallback: bool
    generated: bool
    reason: str | None = None          # router, low_confidence or injection_guard (WP5)
    search_query: str | None = None    # what the RAG path searched for, after resolving a follow-up (WP5)
    session_id: str


def create_app(settings: Settings | None = None, classifier=None, assistant=None, load_models: bool = True) -> FastAPI:
    """Tests pass a small classifier and a fake assistant; uvicorn uses the module-level app below."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = app.state
        state.sessions = SessionStore(settings.session_ttl_seconds, settings.max_sessions)
        state.classifier, state.classifier_error = classifier, None
        state.assistant, state.assistant_error = assistant, None
        if state.classifier is None:
            if load_models:
                try:
                    state.classifier = Classifier.load(settings.classifier_dir, settings.max_pixels)
                except ClassifierNotReady as exc:
                    state.classifier_error = str(exc)
            else:
                state.classifier_error = "The classifier was not loaded."
        if state.assistant is None:
            if load_models:
                try:
                    state.assistant = svc.load_assistant(settings.assistant_mode, settings.chat_embed_pause)
                except svc.AssistantNotReady as exc:
                    state.assistant_error = str(exc)
            else:
                state.assistant_error = "The assistant was not loaded."
        for name in ("classifier", "assistant"):
            if getattr(state, f"{name}_error"):
                log.warning("%s not ready: %s", name, getattr(state, f"{name}_error"))
        yield

    app = FastAPI(title="SortSmart API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.frontend_origins), allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])

    @app.middleware("http")
    async def reject_large_uploads(request: Request, call_next):
        length = request.headers.get("content-length")
        if (request.url.path == "/api/classify" and length and length.isdigit()
                and int(length) > settings.max_upload_bytes + MULTIPART_OVERHEAD):
            return JSONResponse(status_code=413, content={"detail": _too_large(settings)})
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        messages = []
        for err in exc.errors():
            where = ".".join(str(part) for part in err.get("loc", ())[1:])
            text = str(err.get("msg", "Invalid value")).removeprefix("Value error, ")
            messages.append(f"{where}: {text}" if where else text)
        return JSONResponse(status_code=422, content={"detail": "; ".join(messages) or "Invalid request."})

    @app.get("/api/health")
    def health(request: Request):
        s = request.app.state
        clf, asst = s.classifier, s.assistant
        return {
            "status": "ok" if clf is not None and asst is not None else "degraded",
            "classifier": {
                "ready": clf is not None,
                "version": clf.version if clf else None,
                "classes": clf.class_names if clf else [],
                "stand_in": bool(clf and clf.stand_in),
                "error": s.classifier_error,
            },
            "assistant": {
                "ready": asst is not None,
                "mode": asst.mode if asst else settings.assistant_mode,
                **(asst.info if asst else {}),
                "error": s.assistant_error,
            },
        }

    @app.post("/api/classify", response_model=ClassifyResponse)
    def classify(request: Request, file: Annotated[UploadFile, File()],
                 session_id: Annotated[str | None, Form(pattern=SESSION_ID_PATTERN)] = None):
        session_id = session_id or new_session_id()
        clf = request.app.state.classifier
        if clf is None:
            raise HTTPException(503, f"The classifier is not loaded. {request.app.state.classifier_error}")
        data = file.file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, _too_large(settings))
        if not data:
            raise HTTPException(422, "The file is empty. Choose a photo.")
        try:
            result = clf.predict(data)
        except InvalidImage as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            log.exception("classifier failed")
            raise HTTPException(500, "The classifier failed on this photo.") from exc
        request.app.state.sessions.set_prediction(session_id, result)
        return {**result, "session_id": session_id}

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest, request: Request):
        asst = request.app.state.assistant
        if asst is None:
            raise HTTPException(503, f"The assistant is not ready. {request.app.state.assistant_error}")
        last = request.app.state.sessions.last_prediction(req.session_id)
        try:
            reply = asst.reply(req.message, req.session_id, last)
        except svc.AssistantFailed as exc:
            if exc.rate_limited:
                raise HTTPException(429, "The language model is busy or too slow right now (rate limit, daily quota "
                                         "or high demand). Try again later.") from exc
            raise HTTPException(502, "The assistant could not answer right now. The photo classifier still works.") from exc
        return {**reply, "session_id": req.session_id}

    return app


def _too_large(settings: Settings) -> str:
    return f"The photo is larger than {settings.max_upload_bytes / (1024 * 1024):g} MB."


app = create_app()
