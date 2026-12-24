"""llm.py: retries on 429 and 503, and the Gemini fallback model. No network: a fake client stands in for Gemini."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import llm
from backend import assistant_service as svc


def test_unconfigured_install_uses_offline_chat(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert llm.provider() == "fake"
    assert llm.chat_model_name() == "fake-chat"
    assert llm.embedding_model_name() == "fake:hashed-words:768"


def test_template_key_never_starts_a_gemini_client(monkeypatch):
    monkeypatch.setattr(llm, "_gemini_client", None)
    monkeypatch.setenv("GEMINI_API_KEY", "your-key-here")
    with pytest.raises(RuntimeError, match="Set GEMINI_API_KEY") as exc:
        llm._gemini()
    assert str(llm.ENV_FILE.parent) not in str(exc.value)


class FakeApiError(Exception):
    """Shaped like google.genai's APIError: an HTTP status in .code and the reason in the text."""

    def __init__(self, code: int, text: str):
        super().__init__(f"{code} {text}")
        self.code = code


class APITimeoutError(Exception):
    """Same name as google-genai's client-side timeout error."""


OVERLOADED = FakeApiError(503, "UNAVAILABLE. The model is currently experiencing high demand.")
RATE_LIMITED = FakeApiError(429, "RESOURCE_EXHAUSTED. Quota exceeded.")
DAILY_QUOTA = FakeApiError(429, "Rate limit exceeded for model main-model (limit: 20 requests per day on Free Tier).")
BAD_REQUEST = FakeApiError(400, "INVALID_ARGUMENT. Bad schema.")
TIMED_OUT = APITimeoutError("Request timed out. This is a client-side timeout.")


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


class FakeGemini:
    """interactions.create(...) fails for the models in `failing` and answers for every other model."""

    def __init__(self, failing: dict[str, Exception]):
        self.failing, self.calls, self.timeouts = failing, [], []
        self.interactions = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.calls.append(kwargs["model"])
        self.timeouts.append(kwargs.get("timeout"))
        if kwargs["model"] in self.failing:
            raise self.failing[kwargs["model"]]
        return SimpleNamespace(output_text=f"answer from {kwargs['model']}")


@pytest.fixture
def gemini(monkeypatch):
    """Switch llm.py to Gemini with a fake client; returns a function that sets which models fail."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_MODEL", "main-model")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "backup-model")
    monkeypatch.delenv("GEMINI_TIMEOUT", raising=False)

    def use(failing: dict[str, Exception]) -> FakeGemini:
        client = FakeGemini(failing)
        monkeypatch.setattr(llm, "_gemini", lambda: client)
        return client
    return use


@pytest.mark.parametrize("error,busy,unavailable", [
    (OVERLOADED, True, True), (RATE_LIMITED, True, True), (DAILY_QUOTA, True, True),
    (TIMED_OUT, False, True), (BAD_REQUEST, False, False)])
def test_busy_means_429_or_503_and_unavailable_adds_timeouts(error, busy, unavailable):
    assert llm.is_busy(error) is busy
    assert llm.is_unavailable(error) is unavailable


@pytest.mark.parametrize("error", [DAILY_QUOTA, TIMED_OUT])
def test_retry_gives_up_at_once_on_a_daily_quota_or_a_timeout(error):
    calls = []

    def fails():
        calls.append(1)
        raise error
    with pytest.raises(type(error)):
        llm.with_retry(fails)
    assert len(calls) == 1


def test_retry_waits_through_a_503_and_then_succeeds():
    replies = iter([OVERLOADED, OVERLOADED, "ok"])

    def flaky():
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        return r
    assert llm.with_retry(flaky) == "ok"


def test_retry_does_not_repeat_other_errors():
    calls = []

    def broken():
        calls.append(1)
        raise BAD_REQUEST
    with pytest.raises(FakeApiError):
        llm.with_retry(broken)
    assert len(calls) == 1


def test_main_model_answers_when_it_is_available(gemini):
    client = gemini({})
    assert llm.generate("Where do pizza boxes go?") == "answer from main-model"
    assert client.calls == ["main-model"] and llm.last_chat_model == "main-model"


@pytest.mark.parametrize("error", [OVERLOADED, RATE_LIMITED])
def test_busy_main_model_falls_back_after_its_retries(gemini, error):
    client = gemini({"main-model": error})
    assert llm.generate("Where do pizza boxes go?") == "answer from backup-model"
    assert client.calls == ["main-model"] * 4 + ["backup-model"]
    assert llm.last_chat_model == "backup-model"


@pytest.mark.parametrize("error", [TIMED_OUT, DAILY_QUOTA])
def test_slow_or_used_up_main_model_falls_back_without_retrying(gemini, error):
    client = gemini({"main-model": error})
    assert llm.generate("Where do pizza boxes go?") == "answer from backup-model"
    assert client.calls == ["main-model", "backup-model"]


def test_every_chat_call_has_a_time_limit(gemini, monkeypatch):
    client = gemini({})
    llm.generate("Where do pizza boxes go?")
    monkeypatch.setenv("GEMINI_TIMEOUT", "12.5")
    llm.generate("Where do pizza boxes go?")
    monkeypatch.setenv("GEMINI_TIMEOUT", "0")
    llm.generate("Where do pizza boxes go?")
    assert client.timeouts == [30.0, 12.5, None]


def test_the_library_does_not_retry_on_its_own():
    """Its retries follow Retry-After: on a used-up daily quota one call could wait for hours."""
    assert llm._http_options().retry_options.attempts == 1


def test_other_errors_do_not_fall_back(gemini):
    client = gemini({"main-model": BAD_REQUEST})
    with pytest.raises(FakeApiError):
        llm.generate("Where do pizza boxes go?")
    assert client.calls == ["main-model"]


def test_empty_fallback_setting_turns_the_fallback_off(gemini, monkeypatch):
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "")
    client = gemini({"main-model": OVERLOADED})
    with pytest.raises(FakeApiError):
        llm.generate("Where do pizza boxes go?")
    assert "backup-model" not in client.calls


def test_both_models_busy_is_reported_as_busy(gemini):
    gemini({"main-model": OVERLOADED, "backup-model": OVERLOADED})
    with pytest.raises(FakeApiError) as caught:
        llm.generate("Where do pizza boxes go?")
    assert llm.is_busy(caught.value)


def test_fallback_is_listed_in_info_and_never_equals_the_main_model(gemini, monkeypatch):
    assert llm.info()["fallback_chat_model"] == "backup-model"
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "main-model")
    assert llm.info()["fallback_chat_model"] is None


def test_offline_provider_has_no_fallback():
    assert llm.info()["fallback_chat_model"] is None


@pytest.mark.parametrize("error,busy", [(OVERLOADED, True), (TIMED_OUT, True), (BAD_REQUEST, False)])
def test_backend_reports_an_overloaded_or_slow_model_as_busy(error, busy):
    asst = svc.AgentAssistant.__new__(svc.AgentAssistant)        # skip loading the index and the router

    def fails(*args, **kwargs):
        raise error
    asst._llm, asst._agent, asst._run_turn = llm, None, fails
    with pytest.raises(svc.AssistantFailed) as caught:
        asst.reply("Where do pizza boxes go?", "tab1", None)
    assert caught.value.rate_limited is busy
