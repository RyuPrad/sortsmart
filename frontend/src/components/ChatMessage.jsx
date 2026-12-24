// ChatMessage: one message in the conversation.
//
// An assistant answer shows everything POST /api/chat returns:
//   route       which path the Keras router chose (sorting rules / your photo result / out of scope)
//   confidence  the router's confidence in that route (null when the safety check answered before the router)
//   reason      router, low_confidence or injection_guard
//   generated   true = a language model wrote the text (labelled "AI-generated"); false = a fixed reply
//   sources     the retrieved Waste Wizard / SortSmart guide chunks the answer cites as [1], [2], ...
//   fallback    true when the message went to the safe out-of-scope path

const ROUTES = {
  sorting_rules: { label: "Sorting rules", hint: "Answered from the Toronto Waste Wizard sources (RAG)" },
  my_result: { label: "Your photo result", hint: "Explains your last classifier result" },
  out_of_scope: { label: "Out of scope", hint: "Not a waste-sorting question, or the router was unsure" },
};

// Turns "[1]" in the answer into a small citation marker that matches the numbered source list.
function withCitations(text) {
  return text.split(/(\[\d+\])/g).map((part, i) =>
    /^\[\d+\]$/.test(part) ? (
      <sup key={i} className="cite">{part.slice(1, -1)}</sup>
    ) : (
      part
    )
  );
}

export default function ChatMessage({ message, onRetry, retryDisabled }) {
  const { role, text } = message;

  if (role === "note") {
    return <p className="chat-note">{text}</p>;
  }

  if (role === "user") {
    return (
      <article className="msg user">
        <p>{text}</p>
      </article>
    );
  }

  if (message.error) {
    return (
      <article className="msg assistant error" role="alert">
        <p className="msg-error-title">Something went wrong</p>
        <p>{text}</p>
        {message.retryText && (
          <button type="button" className="link-button" onClick={onRetry} disabled={retryDisabled}>
            Try again
          </button>
        )}
      </article>
    );
  }

  const route = ROUTES[message.route];
  const sources = message.sources ?? [];

  return (
    <article className="msg assistant">
      {route && (
        <div className="msg-meta">
          <span className={`badge route-${message.route}`} title={route.hint}>{route.label}</span>
          {typeof message.confidence === "number" ? (
            <span className="meta-item" title="How confident the Keras router was in choosing this route">
              router confidence {Math.round(message.confidence * 100)}%
            </span>
          ) : message.reason === "injection_guard" ? (
            <span className="meta-item" title="A safety check stopped this message before the router or any model">
              stopped by the safety check
            </span>
          ) : null}
          <span className={`meta-item tag ${message.generated ? "ai" : "fixed"}`}>
            {message.simulated ? "Simulated reply" : message.generated ? "AI-generated" : "Fixed reply"}
          </span>
        </div>
      )}

      <p className="msg-text">{withCitations(text)}</p>

      {message.fallback && (
        <p className="msg-footnote">
          Tip: name a specific item, for example "Where do batteries go?", or ask about your photo result.
        </p>
      )}
      {message.generated && !message.simulated && (
        <p className="msg-footnote">AI answers can be wrong. Check the sources or the City of Toronto's Waste Wizard.</p>
      )}

      {sources.length > 0 && (
        <details className="sources">
          <summary>Sources ({sources.length})</summary>
          <ol>
            {sources.map((s) => (
              <li key={s.n}>
                <div className="source-head">
                  <span className="cite">{s.n}</span>
                  <span className="source-name">{s.source}</span>
                  <span className="source-score" title="Similarity between your question and this passage">
                    similarity {Number(s.score).toFixed(2)}
                  </span>
                </div>
                <p className="source-text">{s.text}</p>
              </li>
            ))}
          </ol>
        </details>
      )}
    </article>
  );
}
