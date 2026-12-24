"""Shared test fixtures. Every test runs offline: LLM_PROVIDER=fake, and a small untrained model stands in for
the trained classifier (same input and output contract, 32 x 32 input so it is fast)."""
from __future__ import annotations

import dataclasses
import io
import os

os.environ["LLM_PROVIDER"] = "fake"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pytest  # noqa: E402
from PIL import Image  # noqa: E402

TEST_INPUT = (32, 32)


def image_bytes(fmt: str = "JPEG", size=(48, 40), color=(200, 30, 30), mode: str = "RGB", **save_kwargs) -> bytes:
    buf = io.BytesIO()
    fill = color if mode in ("RGB", "RGBA") else 0
    Image.new(mode, size, fill).save(buf, fmt, **save_kwargs)
    return buf.getvalue()


class FakeAssistant:
    mode = "fake-test"
    info = {"provider": "test", "chat_model": "test-chat", "embedding_model": "test-embed"}

    def __init__(self, error: Exception | None = None):
        self.error, self.calls = error, []

    def reply(self, message, session_id, last_prediction):
        self.calls.append({"message": message, "session_id": session_id, "last_prediction": last_prediction})
        if self.error:
            raise self.error
        return {"answer": "Clean pizza boxes go in the Blue Bin [1].", "route": "sorting_rules", "confidence": 0.9,
                "sources": [{"n": 1, "source": "blue_bin.txt", "text": "Pizza boxes...", "score": 0.71}],
                "fallback": False, "generated": True}


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    from make_standin_model import save_standin
    return save_standin(tmp_path_factory.mktemp("classifier"), input_size=TEST_INPUT)


@pytest.fixture(scope="session")
def classifier(model_dir):
    from backend.inference import Classifier
    return Classifier.load(model_dir)


@pytest.fixture
def settings(tmp_path):
    from backend.config import Settings
    return dataclasses.replace(Settings.from_env(), classifier_dir=tmp_path / "no-model", assistant_mode="stub",
                               max_upload_bytes=200_000)


@pytest.fixture
def make_client(classifier, settings):
    from fastapi.testclient import TestClient
    from backend.main import create_app
    opened = []

    def make(assistant=None, clf=classifier, load_models=False, **changes):
        app = create_app(dataclasses.replace(settings, **changes), classifier=clf, assistant=assistant,
                         load_models=load_models)
        client = TestClient(app)
        client.__enter__()
        opened.append(client)
        return client

    yield make
    for client in opened:
        client.__exit__(None, None, None)
