// HealthBar: shows what GET /api/health reports, so the user (and the demo audience) can see at a glance
// whether the image classifier and the AI assistant are loaded, and which models answer.

function Status({ state, label, detail }) {
  // state: "ok" | "warn" | "down"
  return (
    <div className={`status-item ${state}`}>
      <span className="status-dot" aria-hidden="true" />
      <span className="status-label">{label}</span>
      <span className="status-detail">{detail}</span>
    </div>
  );
}

export default function HealthBar({ health, onRetry }) {
  if (health === null) {
    return (
      <div className="health" role="status">
        <Status state="warn" label="Server" detail="connecting..." />
      </div>
    );
  }

  if (health.unreachable) {
    return (
      <div className="health" role="alert">
        <Status state="down" label="Server" detail={health.message} />
        <button type="button" className="link-button" onClick={onRetry}>Check again</button>
      </div>
    );
  }

  const c = health.classifier ?? {};
  const a = health.assistant ?? {};

  let classifierState = "down";
  let classifierDetail = c.error || "not loaded";
  if (c.ready) {
    classifierState = c.stand_in ? "warn" : "ok";
    classifierDetail = c.stand_in ? "stand-in model (untrained, results are not real)" : `model ${c.version}`;
  }

  let assistantState = "down";
  let assistantDetail = a.error || "not ready";
  if (a.ready) {
    if (a.mode === "stub") {
      assistantState = "warn";
      assistantDetail = "stub mode (canned replies)";
    } else if (a.provider === "fake") {
      assistantState = "warn";
      assistantDetail = "offline demo · simulated replies";
    } else {
      assistantState = "ok";
      assistantDetail = `${a.provider} · ${a.chat_model}`;
    }
  }

  return (
    <div className="health" role="status">
      <Status state={classifierState} label="Image classifier" detail={classifierDetail} />
      <Status state={assistantState} label="AI assistant" detail={assistantDetail} />
      {health.status !== "ok" && (
        <button type="button" className="link-button" onClick={onRetry}>Check again</button>
      )}
    </div>
  );
}
