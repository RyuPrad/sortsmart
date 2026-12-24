// App: the page layout and the state the two panels share.
//
// Reused from the COMP 258 Week 12 lecture code (Fall 2026), app/frontend/. SortSmart changes: the single chat
// component became a two-panel page (photo classifier + AI assistant) with shared session and photo state, the
// fetch calls moved to api.js, and the chat moved to components/ (route names, labels and sources for our API).
//
//   sessionId   one id for both /api/classify and /api/chat, which links the photo result to the conversation
//   prediction  the last classifier result, shown in the photo panel and used by the chat panel
//   health      what GET /api/health says is loaded
//
// "Start over" makes a new session id. Both panels are keyed by it, so React rebuilds them empty, and the
// backend starts a fresh conversation with no photo result for the new id.

import { useCallback, useEffect, useState } from "react";
import { getHealth } from "./api.js";
import { newSessionId } from "./session.js";
import HealthBar from "./components/HealthBar.jsx";
import ImageClassifier from "./components/ImageClassifier.jsx";
import ChatPanel from "./components/ChatPanel.jsx";

const HEALTH_RETRY_MS = 15000;

export default function App() {
  const [sessionId, setSessionId] = useState(newSessionId);
  const [prediction, setPrediction] = useState(null);
  const [health, setHealth] = useState(null);

  const checkHealth = useCallback(() => {
    getHealth()
      .then(setHealth)
      .catch((err) => setHealth({ unreachable: true, message: err.message }));
  }, []);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  // While something is missing (server down, a model not loaded), check again now and then, so the page
  // notices when the backend comes up without a reload.
  useEffect(() => {
    if (health === null || health.status === "ok") return undefined;
    const timer = setInterval(checkHealth, HEALTH_RETRY_MS);
    return () => clearInterval(timer);
  }, [health, checkHealth]);

  function startOver() {
    setPrediction(null);
    setSessionId(newSessionId());
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <svg className="logo" viewBox="0 0 24 24" width="34" height="34" aria-hidden="true">
            <path
              fill="currentColor"
              d="M9 3v1H4v2h1v13a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V6h1V4h-5V3H9zm-2 3h10v13H7V6zm2 2v9h2V8H9zm4 0v9h2V8h-2z"
            />
          </svg>
          <div>
            <h1>SortSmart</h1>
            <p className="tagline">Waste-sorting help for Toronto residents</p>
          </div>
        </div>
        <button type="button" className="secondary" onClick={startOver} title="Clear the photo and the conversation">
          Start over
        </button>
      </header>

      <HealthBar health={health} onRetry={checkHealth} />

      <main className="layout">
        <ImageClassifier
          key={`photo-${sessionId}`}
          sessionId={sessionId}
          prediction={prediction}
          onResult={setPrediction}
          classifier={health?.classifier}
        />
        <ChatPanel
          key={`chat-${sessionId}`}
          sessionId={sessionId}
          prediction={prediction}
          assistant={health?.assistant}
        />
      </main>

      <footer className="footer">
        Sorting rules come from the City of Toronto Waste Wizard data (December 2023 snapshot) and may have changed.
        The classifier and the AI assistant can be wrong, so check the City of Toronto's current guidance. Contains
        information licensed under the Open Government Licence – Toronto.
      </footer>
    </div>
  );
}
