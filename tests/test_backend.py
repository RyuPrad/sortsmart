"""HTTP behaviour of the backend: health, classify, chat, and how errors reach the browser."""
from __future__ import annotations

import os

import pytest

from backend import assistant_service as svc
from conftest import FakeAssistant, image_bytes


def upload(client, data, name="item.jpg", kind="image/jpeg", session_id="tab1"):
    return client.post("/api/classify", files={"file": (name, data, kind)}, data={"session_id": session_id})


def test_health_reports_both_parts(make_client):
    body = make_client(assistant=FakeAssistant()).get("/api/health").json()
    assert body["status"] == "ok"
    assert body["classifier"]["ready"] and len(body["classifier"]["classes"]) == 6
    assert body["assistant"]["ready"] and body["assistant"]["provider"] == "test"


def test_health_explains_what_is_missing(make_client):
    body = make_client(clf=None, load_models=True).get("/api/health").json()
    assert body["status"] == "degraded"
    assert "not found in" in body["classifier"]["error"]
    assert body["assistant"]["mode"] == "stub" and body["assistant"]["ready"]


def test_classify_returns_the_contract(make_client):
    r = upload(make_client(), image_bytes())
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"label", "confidence", "probabilities", "low_confidence", "low_confidence_threshold",
                         "model_version", "stand_in", "session_id"}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("data, name, kind, status, message", [
    (b"hello", "notes.txt", "text/plain", 400, "not a readable image"),
    (b"", "empty.jpg", "image/jpeg", 422, "empty"),
    (os.urandom(150_000) + b"x" * 60_000, "big.jpg", "image/jpeg", 413, "larger than"),
], ids=["text", "empty", "too-large"])
def test_classify_rejects_bad_files(make_client, data, name, kind, status, message):
    r = upload(make_client(), data, name, kind)
    assert r.status_code == status and message in r.json()["detail"]


def test_oversized_upload_is_refused_before_it_is_read(make_client):
    r = upload(make_client(max_upload_bytes=1000), b"x" * 70_000)
    assert r.status_code == 413


def test_classify_needs_a_file_and_a_valid_session(make_client):
    client = make_client()
    assert client.post("/api/classify", data={"session_id": "tab1"}).status_code == 422
    r = upload(client, image_bytes(), session_id="../../etc")
    assert r.status_code == 422 and "session_id" in r.json()["detail"]


def test_classify_without_a_model_is_503(make_client):
    r = upload(make_client(clf=None), image_bytes())
    assert r.status_code == 503 and "not loaded" in r.json()["detail"]


def test_chat_sees_the_last_photo_of_the_same_session_only(make_client):
    fake = FakeAssistant()
    client = make_client(assistant=fake)
    label = upload(client, image_bytes(), session_id="tab1").json()["label"]
    r = client.post("/api/chat", json={"message": "  Why did it say that?  ", "session_id": "tab1"})
    assert r.status_code == 200 and r.json()["generated"] is True
    assert fake.calls[-1]["message"] == "Why did it say that?"
    assert fake.calls[-1]["last_prediction"]["label"] == label
    client.post("/api/chat", json={"message": "hi", "session_id": "tab2"})
    assert fake.calls[-1]["last_prediction"] is None


@pytest.mark.parametrize("payload, message", [
    ({"message": "   "}, "Type a question first"),
    ({"message": "x" * 1001}, "at most 1000"),
    ({"message": "hi", "session_id": "bad id!"}, "session_id"),
])
def test_chat_rejects_bad_requests(make_client, payload, message):
    r = make_client(assistant=FakeAssistant()).post("/api/chat", json=payload)
    assert r.status_code == 422 and message in r.json()["detail"]


def test_chat_failures_become_short_messages(make_client):
    failing = FakeAssistant(error=svc.AssistantFailed("internal detail from the provider"))
    r = make_client(assistant=failing).post("/api/chat", json={"message": "Where do cans go?"})
    assert r.status_code == 502
    assert "internal detail" not in r.text and "classifier still works" in r.json()["detail"]
    limited = FakeAssistant(error=svc.AssistantFailed("429", rate_limited=True))
    assert make_client(assistant=limited).post("/api/chat", json={"message": "Cans?"}).status_code == 429


def test_chat_without_an_assistant_is_503(make_client):
    r = make_client(assistant=None).post("/api/chat", json={"message": "Where do cans go?"})
    assert r.status_code == 503 and "not ready" in r.json()["detail"]


def test_stub_assistant_is_labelled(make_client):
    r = make_client(load_models=True).post("/api/chat", json={"message": "Where do cans go?"})
    assert r.status_code == 200
    assert r.json()["answer"].startswith("(stub assistant") and r.json()["generated"] is False


def test_gemini_without_a_key_is_reported_not_crashed(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "your-key-here")
    with pytest.raises(svc.AssistantNotReady, match="GEMINI_API_KEY is not set"):
        svc.AgentAssistant()


def test_chat_passes_the_route_reason_and_search_query(make_client):
    class ReasonAssistant(FakeAssistant):
        def reply(self, message, session_id, last_prediction):
            return {**super().reply(message, session_id, last_prediction), "reason": "router",
                    "search_query": "Where do pizza boxes go? And if it is greasy?"}

    body = make_client(assistant=ReasonAssistant()).post("/api/chat", json={"message": "And if it is greasy?"}).json()
    assert body["reason"] == "router" and body["search_query"].endswith("greasy?")
    plain = make_client(assistant=FakeAssistant()).post("/api/chat", json={"message": "Cans?"}).json()
    assert plain["reason"] is None and plain["search_query"] is None


def test_clients_without_a_session_id_never_share_a_session(make_client):
    fake = FakeAssistant()
    client = make_client(assistant=fake)
    first = client.post("/api/classify", files={"file": ("a.jpg", image_bytes(), "image/jpeg")}).json()["session_id"]
    second = client.post("/api/classify", files={"file": ("b.jpg", image_bytes(), "image/jpeg")}).json()["session_id"]
    assert first.startswith("api-") and second.startswith("api-") and first != second
    chat = client.post("/api/chat", json={"message": "Why did it say that?"}).json()
    assert chat["session_id"].startswith("api-") and fake.calls[-1]["last_prediction"] is None
    client.post("/api/chat", json={"message": "Why did it say that?", "session_id": first})
    assert fake.calls[-1]["last_prediction"] is not None          # the returned id continues that session


def test_a_damaged_model_file_is_reported_not_crashed(make_client, model_dir, tmp_path):
    import shutil
    broken = tmp_path / "broken"
    shutil.copytree(model_dir, broken)
    (broken / "waste_classifier.keras").write_bytes(b"not a keras file")
    body = make_client(clf=None, load_models=True, classifier_dir=broken).get("/api/health").json()
    assert body["status"] == "degraded" and "could not be loaded" in body["classifier"]["error"]
    (broken / "classifier_meta.json").write_text("{not json", encoding="utf-8")
    body = make_client(clf=None, load_models=True, classifier_dir=broken).get("/api/health").json()
    assert "could not be read" in body["classifier"]["error"]
