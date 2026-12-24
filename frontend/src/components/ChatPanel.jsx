// ChatPanel: the clearly labelled AI assistant. Sends questions to POST /api/chat.
//
// Conversation memory: the backend keeps the history per session_id (LangGraph checkpointer), so follow-ups such
// as "And if it is greasy?" work as long as every message uses the same session id. The page only keeps the
// messages to display them.
//
// Photo context: the backend passes this session's last photo result to the assistant, which uses it on the
// "my_result" route ("Why did it say glass?"). The sorting-rules route searches the sources with the question
// text only, so the suggested questions name the material explicitly ("Where does glass go in Toronto?").

import { useEffect, useRef, useState } from "react";
import { MAX_MESSAGE_LENGTH, sendChat } from "../api.js";
import ChatMessage from "./ChatMessage.jsx";
import { pct } from "./ClassificationResult.jsx";

const WELCOME =
  "Hi! I'm the SortSmart assistant. Ask me where an item goes in Toronto, or classify a photo and ask me about " +
  "the result.";
const GENERAL_SUGGESTIONS = ["Where do pizza boxes go?", "Can I recycle coffee cups?", "Where do batteries go?"];
const RETRYABLE = new Set([0, 429, 500, 502, 503, 504]);

let nextId = 1;
const msg = (fields) => ({ id: nextId++, ...fields });

export default function ChatPanel({ sessionId, prediction, assistant }) {
  const [messages, setMessages] = useState(() => [msg({ role: "assistant", text: WELCOME, intro: true })]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const logRef = useRef(null);
  const announced = useRef(null);

  // Tell the user in the conversation when a new photo result becomes available to the assistant.
  useEffect(() => {
    if (!prediction || announced.current === prediction.id) return;
    announced.current = prediction.id;
    setMessages((m) => [
      ...m,
      msg({
        role: "note",
        text:
          `Photo classified as ${prediction.label} (${pct(prediction.confidence)}` +
          `${prediction.low_confidence ? ", marked unsure" : ""}). You can ask the assistant about it.`,
      }),
    ]);
  }, [prediction]);

  // Keep the newest message in view (scrolls the chat box only, not the whole page).
  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages, busy]);

  async function send(rawText, retryOfId = null) {
    const text = rawText.trim();
    if (!text || busy) return;

    if (retryOfId === null) {
      setMessages((m) => [...m, msg({ role: "user", text })]);
      setInput("");
    } else {
      setMessages((m) => m.filter((x) => x.id !== retryOfId)); // the error is replaced by the new attempt
    }
    setBusy(true);
    try {
      const data = await sendChat(text, sessionId);
      setMessages((m) => [
        ...m,
        msg({
          role: "assistant",
          text: data.answer,
          route: data.route,
          confidence: data.confidence,
          sources: data.sources,
          generated: data.generated,
          simulated: data.generated && assistant?.provider === "fake",
          fallback: data.fallback,
          reason: data.reason,
        }),
      ]);
    } catch (err) {
      setMessages((m) => [
        ...m,
        msg({ role: "assistant", error: true, text: err.message, retryText: RETRYABLE.has(err.status) ? text : null }),
      ]);
    } finally {
      setBusy(false);
    }
  }

  const suggestions = prediction
    ? [
        `Why did it say ${prediction.label}?`,
        `Where does ${prediction.label} go in Toronto?`,
        "How sure is the classifier about my photo?",
      ]
    : GENERAL_SUGGESTIONS;
  const remaining = MAX_MESSAGE_LENGTH - input.length;

  return (
    <section className="panel chat-panel" aria-labelledby="chat-title">
      <div className="panel-head">
        <h2 id="chat-title">
          <span className="step">2</span> Ask the AI assistant
          <span className="ai-label">AI</span>
        </h2>
        <p className="panel-sub">
          {assistant?.provider === "fake"
            ? "Offline demo with simulated replies and real source excerpts."
            : "Ask about your photo or search Toronto’s Waste Wizard records."}
        </p>
      </div>

      {prediction ? (
        <div className="context-banner">
          <span className={`material-chip small m-${prediction.label}`}>{prediction.label}</span>
          <span>
            The assistant knows your last photo result ({pct(prediction.confidence)}).
          </span>
        </div>
      ) : (
        <div className="context-banner muted">No photo yet. Classify one to ask about the result.</div>
      )}

      {assistant && !assistant.ready && (
        <p className="notice warn">The AI assistant is not ready on the server, so questions will fail for now.</p>
      )}

      <div className="chat-log" ref={logRef} aria-live="polite" aria-label="Conversation">
        {messages.map((m) => (
          <ChatMessage key={m.id} message={m} onRetry={() => send(m.retryText, m.id)} retryDisabled={busy} />
        ))}
        {busy && (
          <div className="msg assistant thinking" role="status">
            <span className="dots" aria-hidden="true"><i /><i /><i /></span>
            SortSmart is thinking...
          </div>
        )}
      </div>

      <div className="suggestions" aria-label="Suggested questions">
        {suggestions.map((s) => (
          <button key={s} type="button" className="chip" onClick={() => send(s)} disabled={busy}>
            {s}
          </button>
        ))}
      </div>

      <form
        className="chat-form"
        onSubmit={(e) => {
          e.preventDefault();
          send(input);
        }}
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask where an item goes, or about your photo..."
          maxLength={MAX_MESSAGE_LENGTH}
          aria-label="Your question"
        />
        <button type="submit" className="primary" disabled={busy || !input.trim()}>
          {busy ? <span className="spinner small" aria-label="Sending" /> : "Send"}
        </button>
      </form>
      {remaining < 100 && <p className="char-count">{remaining} characters left</p>}
      {assistant?.provider === "gemini" && (
        <p className="privacy-note">
          Your questions and your photo's classifier scores (not the photo itself) are sent to Google's Gemini API to
          write the answers. Do not include personal information.
        </p>
      )}
    </section>
  );
}
