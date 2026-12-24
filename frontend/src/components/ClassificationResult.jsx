// ClassificationResult: the image classifier's answer from POST /api/classify.
// Shows the predicted material, its confidence, and a bar for every class, so the user can see how sure the
// model is and which material came second. This is the classifier's output, not generated text.

// Keep a near-certain score such as 99.99% from rounding to 100%.
export const pct = (p) => {
  const nearLimit = (p > 0 && p <= 0.0005) || (p >= 0.9995 && p < 1);
  return (p * 100).toFixed(nearLimit ? 2 : 1) + "%";
};

export default function ClassificationResult({ prediction, isCurrent }) {
  const {
    label,
    confidence,
    probabilities,
    low_confidence: unsure,
    low_confidence_threshold: threshold,
    model_version: version,
    stand_in: standIn,
  } = prediction;
  const ranked = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);

  return (
    <div className={`result ${isCurrent ? "" : "stale"}`} aria-live="polite">
      <p className="eyebrow">{isCurrent ? "Classifier result" : "Last result (previous photo)"}</p>
      <div className="result-head">
        <span className={`material-chip m-${label}`}>{label}</span>
        <span className="result-confidence">
          <strong>{pct(confidence)}</strong> confidence
        </span>
      </div>

      {standIn && (
        <p className="notice warn">
          Stand-in model: this classifier is untrained, so the result is not real. It only tests the page.
        </p>
      )}
      {!standIn && unsure && (
        <p className="notice warn">
          The model is unsure about this photo: its confidence is below {pct(threshold)}, the level chosen on
          validation photos. Results this unsure are wrong much more often, so check the other likely materials below.
        </p>
      )}

      <ul className="bars" aria-label="Probability for each material">
        {ranked.map(([name, p]) => (
          <li key={name} className={name === label ? "top" : ""}>
            <span className="bar-name">{name}</span>
            <span className="bar-track">
              <span className={`bar-fill m-${name}`} style={{ width: `${Math.max(p * 100, 0.5)}%` }} />
            </span>
            <span className="bar-value">{pct(p)}</span>
          </li>
        ))}
      </ul>

      <p className="meta">
        Model {version} · knows six materials only and can be wrong. Ask the assistant where this item goes.
      </p>
    </div>
  );
}
