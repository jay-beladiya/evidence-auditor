"""chat_structured fallback paths with mocked provider responses."""

from types import SimpleNamespace

import pytest

import src.llm as llm

TOOL = {
    "name": "submit_verdict",
    "description": "Submit verdict",
    "parameters": {"type": "object", "properties": {"label": {"type": "string"}}},
}


def _response(content=None, tool_args=None):
    tool_calls = None
    if tool_args is not None:
        tool_calls = [SimpleNamespace(function=SimpleNamespace(arguments=tool_args))]
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class _FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.calls.append(kwargs)
                return outer._responses.pop(0)

        self.chat = SimpleNamespace(completions=_Completions())


@pytest.fixture
def fake_client(monkeypatch):
    def install(responses):
        fake = _FakeClient(responses)
        monkeypatch.setattr(llm, "client", lambda: fake)
        return fake

    return install


def test_tool_call_path(fake_client):
    fake = fake_client([_response(tool_args='{"label": "sufficient"}')])
    assert llm.chat_structured("m", "s", "u", TOOL) == {"label": "sufficient"}
    assert len(fake.calls) == 1
    assert "tools" in fake.calls[0]


def test_content_json_when_no_tool_calls(fake_client):
    fake_client([_response(content='{"label": "insufficient"}', tool_args=None)])
    assert llm.chat_structured("m", "s", "u", TOOL) == {"label": "insufficient"}


def test_fenced_json_content(fake_client):
    fake_client([_response(content='```json\n{"label": "contradictory"}\n```')])
    assert llm.chat_structured("m", "s", "u", TOOL) == {"label": "contradictory"}


def test_retry_with_json_only_instruction(fake_client):
    fake = fake_client([
        _response(content="I cannot use tools."),
        _response(content='{"label": "sufficient"}'),
    ])
    assert llm.chat_structured("m", "s", "u", TOOL) == {"label": "sufficient"}
    assert len(fake.calls) == 2
    assert "tools" not in fake.calls[1]
    assert "ONLY a single JSON object" in fake.calls[1]["messages"][-1]["content"]


def test_failure_raises_clear_error(fake_client):
    fake_client([_response(content=""), _response(content="still not json")])
    with pytest.raises(RuntimeError, match="no parseable JSON"):
        llm.chat_structured("m", "s", "u", TOOL)


def test_extra_body_per_provider(monkeypatch):
    monkeypatch.setattr(llm, "LLM_BASE_URL", "https://openrouter.ai/api/v1")
    assert llm._extra_body_kwargs() == {
        "extra_body": {"reasoning": {"effort": "low", "exclude": True}}
    }
    monkeypatch.setattr(
        llm, "LLM_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    assert llm._extra_body_kwargs() == {
        "extra_body": {
            "google": {
                "thinking_config": {
                    "thinking_level": "low",
                    "include_thoughts": False,
                }
            }
        }
    }
    monkeypatch.setattr(llm, "LLM_BASE_URL", "https://api.openai.com/v1")
    assert llm._extra_body_kwargs() == {}


def test_openrouter_reasoning_low_effort_in_calls(fake_client, monkeypatch):
    monkeypatch.setattr(llm, "LLM_BASE_URL", "https://openrouter.ai/api/v1")
    fake = fake_client([
        _response(content="hi"),
        _response(tool_args='{"label": "sufficient"}'),
    ])
    assert llm.chat("m", "s", "u") == "hi"
    assert llm.chat_structured("m", "s", "u", TOOL) == {"label": "sufficient"}
    for call in fake.calls:
        assert call["extra_body"] == {"reasoning": {"effort": "low", "exclude": True}}
    assert fake.calls[1]["max_tokens"] == 4000
