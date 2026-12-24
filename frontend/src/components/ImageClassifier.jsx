// ImageClassifier: choose a photo (click or drag and drop), preview it, and send it to POST /api/classify.
//
// The file is checked in the browser first (type and size), so the user gets an instant, clear message instead
// of a round trip. The backend checks again; its error messages are shown as they are.

import { useEffect, useRef, useState } from "react";
import { ACCEPTED_TYPES, MAX_UPLOAD_MB, classifyImage } from "../api.js";
import ClassificationResult from "./ClassificationResult.jsx";

const EXTENSIONS = /\.(jpe?g|png|webp)$/i;

function checkFile(file) {
  // Some systems leave file.type empty, so the extension is the second chance.
  if (!ACCEPTED_TYPES.includes(file.type) && !EXTENSIONS.test(file.name)) {
    return "This file type is not supported. Choose a JPEG, PNG or WebP photo.";
  }
  if (file.size === 0) return "The file is empty. Choose another photo.";
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
    return `The photo is larger than ${MAX_UPLOAD_MB} MB. Choose a smaller photo.`;
  }
  return "";
}

function formatSize(bytes) {
  return bytes < 1024 * 1024 ? `${Math.round(bytes / 1024)} KB` : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function ImageClassifier({ sessionId, prediction, onResult, classifier }) {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  // A temporary local URL shows the photo before upload; it is released when the photo changes.
  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function choose(candidate) {
    if (!candidate) return;
    const problem = checkFile(candidate);
    setError(problem);
    if (!problem) setFile(candidate);
  }

  function onDrop(e) {
    e.preventDefault();
    setDragging(false);
    if (!busy) choose(e.dataTransfer.files?.[0]);
  }

  function openPicker() {
    if (!busy) inputRef.current?.click();
  }

  async function classify() {
    if (!file || busy) return;
    setBusy(true);
    setError("");
    try {
      const data = await classifyImage(file, sessionId);
      // id marks each new result, so the chat can announce it once; file links the result to its photo.
      onResult({ ...data, file, id: `${Date.now()}` });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const notReady = classifier && !classifier.ready;
  const isCurrent = Boolean(prediction && file && prediction.file === file);

  return (
    <section className="panel" aria-labelledby="classify-title">
      <div className="panel-head">
        <h2 id="classify-title"><span className="step">1</span> Identify the material</h2>
        <p className="panel-sub">Upload a photo of one item. The image classifier says which material it is.</p>
      </div>

      <div
        className={`dropzone ${dragging ? "dragging" : ""} ${previewUrl ? "has-image" : ""} ${busy ? "busy" : ""}`}
        role="button"
        tabIndex={0}
        aria-label={previewUrl ? "Change photo" : "Choose a photo to classify"}
        onClick={openPicker}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            openPicker();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        {previewUrl ? (
          <img src={previewUrl} alt="Preview of the selected item" className="preview" />
        ) : (
          <div className="dropzone-empty">
            <svg viewBox="0 0 24 24" width="40" height="40" aria-hidden="true">
              <path
                fill="currentColor"
                d="M19 7v2.99s-1.99.01-2 0V7h-3s.01-1.99 0-2h3V2h2v3h3v2h-3zm-3 4V8h-3V5H5c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2v-8h-3zM5 19l3-4 2 3 3-4 4 5H5z"
              />
            </svg>
            <p><strong>Drag a photo here</strong> or click to choose</p>
            <p className="hint">JPEG, PNG or WebP, up to {MAX_UPLOAD_MB} MB</p>
          </div>
        )}
        {busy && (
          <div className="overlay">
            <span className="spinner" aria-hidden="true" /> Classifying...
          </div>
        )}
      </div>

      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED_TYPES.join(",")}
        hidden
        onChange={(e) => {
          choose(e.target.files?.[0]);
          e.target.value = ""; // lets the user choose the same file again
        }}
      />

      {file && (
        <div className="file-row">
          <span className="file-name" title={file.name}>{file.name}</span>
          <span className="file-size">{formatSize(file.size)}</span>
          <button type="button" className="link-button" onClick={openPicker} disabled={busy}>Change</button>
          <button
            type="button"
            className="link-button"
            onClick={() => {
              setFile(null);
              setError("");
            }}
            disabled={busy}
          >
            Remove
          </button>
        </div>
      )}

      <button type="button" className="primary wide" onClick={classify} disabled={!file || busy || isCurrent}>
        {busy ? (
          <>
            <span className="spinner small" aria-hidden="true" /> Classifying...
          </>
        ) : isCurrent ? (
          "Classified"
        ) : (
          "Classify photo"
        )}
      </button>

      {notReady && !error && (
        <p className="notice warn">The image classifier is not loaded on the server yet, so classifying will fail.</p>
      )}
      {error && (
        <p className="notice error" role="alert">
          {error}
        </p>
      )}

      {prediction && <ClassificationResult prediction={prediction} isCurrent={isCurrent} />}
    </section>
  );
}
