"""Exercise the public examples and the two saved networks together, offline."""
import dataclasses

from fastapi.testclient import TestClient

from backend.config import ROOT, Settings
from backend.main import create_app


def test_offline_walkthrough(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = dataclasses.replace(Settings.from_env(), classifier_dir=ROOT / "models", assistant_mode="agent")
    with TestClient(create_app(settings)) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["classifier"]["stand_in"] is False
        assert health["assistant"]["provider"] == "fake"

        for filename, unsure in [("plastic32.jpg", False), ("glass463.jpg", True)]:
            photo = (ROOT / "examples" / filename).read_bytes()
            response = client.post("/api/classify", files={"file": (filename, photo, "image/jpeg")})
            assert response.status_code == 200
            result = response.json()
            # The glass jar is an intentional failure case. Its winning class is wrong.
            assert result["label"] == "plastic"
            assert result["low_confidence"] is unsure
            question = {"message": "Why did it say plastic?", "session_id": result["session_id"]}
            answer = client.post("/api/chat", json=question).json()
            assert answer["route"] == "my_result" and "plastic" in answer["answer"]
            assert ("below the warning threshold" in answer["answer"]) is unsure

        lookup = client.post("/api/chat", json={"message": "Where do batteries go?"}).json()
        assert lookup["route"] == "sorting_rules" and "[1]" in lookup["answer"]
        source = lookup["sources"][0]
        assert source["n"] == 1 and "household batteries" in source["text"]
        # The chunk begins with instructions for an unrelated item.
        assert source["text"].splitlines()[0] not in lookup["answer"]
