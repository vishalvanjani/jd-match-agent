"""Checks GeminiLLM's prompt plumbing and response parsing with a stubbed client.

These tests never call the real API, so they do not prove the model names or
the account work. They do catch malformed-response handling bugs.
"""
import json
import math
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.llm import GeminiLLM


class StubModels:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def generate_content(self, *, model, contents, config):
        self.calls.append((model, contents))
        return SimpleNamespace(text=self.replies.pop(0))

    def embed_content(self, *, model, contents, config):
        assert config.output_dimensionality == 8
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0] + [0.0] * 6) for _ in contents])


@pytest.fixture
def gemini():
    def make(*replies):
        llm = GeminiLLM(Settings(_env_file=None, gemini_api_key="test-key", embed_dim=8))
        llm._client = SimpleNamespace(models=StubModels(replies))
        return llm
    return make


def test_embeddings_are_batched_and_normalised(gemini):
    vectors = gemini().embed([f"t{i}" for i in range(120)])
    assert len(vectors) == 120
    assert math.isclose(sum(v * v for v in vectors[0]), 1.0)


def test_extract_requirements_cleans_model_output(gemini):
    llm = gemini(json.dumps({"requirements": [
        {"text": "Python", "priority": "must", "keywords": ["Python"]},
        {"text": "Kubernetes", "priority": "optional", "keywords": []},
        {"text": "  "},
    ]}))
    reqs = llm.extract_requirements("job text")
    assert reqs == [
        {"text": "Python", "priority": "must", "keywords": ["python"]},
        {"text": "Kubernetes", "priority": "must", "keywords": []},
    ]


def test_grade_keeps_order_and_fills_gaps(gemini):
    llm = gemini(json.dumps({"grades": [{"index": 1, "score": 7, "reason": "shown"}, {"index": "x"}]}))
    grades = llm.grade([
        {"requirement": "a", "keywords": [], "evidence": []},
        {"requirement": "b", "keywords": [], "evidence": ["e"]},
    ])
    assert grades[0] == {"score": 0.0, "reason": "No grade returned.", "quote": ""}
    assert grades[1] == {"score": 1.0, "reason": "shown", "quote": ""}  # clamped to 0..1


def test_invalid_json_is_retried_once_then_raises(gemini):
    assert gemini("not json", json.dumps({"queries": ["q1"]})).rewrite_queries(["r1", "r2"]) == ["q1", "r2"]
    with pytest.raises(RuntimeError):
        gemini("nope", "still nope").rewrite_queries(["r1"])


def test_missing_key_is_a_clear_error():
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiLLM(Settings(_env_file=None, gemini_api_key=""))


def test_throttle_spaces_out_calls(monkeypatch):
    import app.llm as llm_module

    clock = {"t": 100.0}
    sleeps = []
    monkeypatch.setattr(llm_module.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: (sleeps.append(s), clock.__setitem__("t", clock["t"] + s)))
    llm = GeminiLLM(Settings(_env_file=None, gemini_api_key="k", embed_dim=8, gemini_min_interval=4))
    llm._throttle()
    clock["t"] += 1.0
    llm._throttle()
    assert sleeps == [3.0]
