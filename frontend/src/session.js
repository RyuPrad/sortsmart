// session.js: the conversation id shared by the photo panel and the chat panel.
//
// The backend keys two things by session_id:
//   - the last photo result (backend/sessions.py), which /api/classify stores and /api/chat passes to the assistant
//   - the chat history (the LangGraph checkpointer, thread_id = session_id), which makes follow-up questions work
// So sending the SAME id to both endpoints is what links a photo to the conversation. A new id = a fresh start.

export function newSessionId() {
  // crypto.randomUUID only exists on https or localhost; the fallback keeps the page usable on a LAN address.
  const raw = globalThis.crypto?.randomUUID
    ? globalThis.crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
  // The backend accepts ^[A-Za-z0-9_-]{1,64}$
  return `web-${raw.replace(/[^A-Za-z0-9_-]/g, "")}`.slice(0, 64);
}
