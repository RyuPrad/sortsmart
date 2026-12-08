// api.js: every call from the page to the FastAPI backend goes through this file.
//
// The page uses relative paths (/api/...). In development, Vite forwards them to http://localhost:8000
// (see vite.config.js), so the browser needs no CORS settings and never sees an API key.
//
// The backend answers errors as {"detail": "a short message"}. request() turns every failure - an HTTP error,
// a server that is not running, a timeout - into an ApiError whose message can be shown to the user as it is.

export const MAX_UPLOAD_MB = 5; // must match MAX_UPLOAD_MB in the backend's .env (default 5)
export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
export const MAX_MESSAGE_LENGTH = 1000; // the backend accepts 1 to 1000 characters

const NOT_REACHABLE =
  "Cannot reach the SortSmart server. Make sure the backend is running (uvicorn backend.main:app --port 8000).";

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status; // 0 = no answer from the server (network error or timeout)
  }
}

async function request(path, options = {}, timeoutMs = 30000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let res;
  try {
    res = await fetch(path, { ...options, signal: controller.signal });
  } catch (err) {
    if (err.name === "AbortError") {
      throw new ApiError("The server took too long to answer. Please try again.");
    }
    throw new ApiError(NOT_REACHABLE);
  } finally {
    clearTimeout(timer);
  }

  // Read the body as text first: when the backend is down, the Vite proxy answers 500 with a non-JSON body.
  const body = await res.text();
  let data = null;
  try {
    data = body ? JSON.parse(body) : null;
  } catch {
    data = null;
  }

  if (!res.ok) {
    if (typeof data?.detail === "string" && data.detail) throw new ApiError(data.detail, res.status);
    if (data === null && (res.status === 500 || res.status === 502 || res.status === 504)) {
      throw new ApiError(NOT_REACHABLE, res.status);
    }
    throw new ApiError(`The request failed (HTTP ${res.status}).`, res.status);
  }
  if (data === null) throw new ApiError("The server sent an unexpected answer.", res.status);
  return data;
}

/** GET /api/health -> {status, classifier: {...}, assistant: {...}} */
export function getHealth() {
  return request("/api/health", {}, 8000);
}

/** POST /api/classify (multipart form) -> {label, confidence, probabilities, model_version, stand_in, session_id} */
export function classifyImage(file, sessionId) {
  const form = new FormData();
  form.append("file", file);
  form.append("session_id", sessionId); // the same id as the chat, so the assistant can explain this result
  return request("/api/classify", { method: "POST", body: form }, 60000);
}

/** POST /api/chat (JSON) -> {answer, route, confidence, sources, fallback, generated, session_id} */
export function sendChat(message, sessionId) {
  return request(
    "/api/chat",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, session_id: sessionId }),
    },
    90000 // a real language model can take a while
  );
}
