import pytest

from app.config import Settings
from app.graph import Matcher
from app.llm import FakeLLM
from app.store import MemoryStore


@pytest.fixture
def settings():
    # _env_file=None keeps a developer's .env from changing test behaviour.
    return Settings(_env_file=None, llm_provider="fake", embed_dim=256, database_url="", store_path="")


@pytest.fixture
def matcher(settings):
    return Matcher(MemoryStore(), FakeLLM(dim=settings.embed_dim), settings)
