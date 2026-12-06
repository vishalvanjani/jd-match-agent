import os

import pytest

from app.llm import FakeLLM
from app.store import MemoryStore, PgStore

DIM = 64


def _stores():
    yield "memory", lambda: MemoryStore()
    url = os.environ.get("TEST_DATABASE_URL")
    if url:
        yield "pgvector", lambda: PgStore(url, DIM)


@pytest.mark.parametrize("name,factory", list(_stores()), ids=lambda v: v if isinstance(v, str) else "")
def test_store_roundtrip_search_and_delete(name, factory):
    store, llm = factory(), FakeLLM(dim=DIM)
    chunks_a = ["Python FastAPI service", "PostgreSQL schema with indexes"]
    chunks_b = ["React TypeScript frontend"]
    a = store.add_document("resume", f"a-{name}", "\n".join(chunks_a), {}, chunks_a, llm.embed(chunks_a))
    b = store.add_document("resume", f"b-{name}", chunks_b[0], {"x": 1}, chunks_b, llm.embed(chunks_b))
    try:
        query = llm.embed(["PostgreSQL indexes"], kind="query")[0]
        hits = store.search(query, 5, doc_id=a.id)
        assert [h.doc_id for h in hits] == [a.id, a.id]
        assert hits[0].text == chunks_a[1]
        assert hits[0].score > hits[1].score

        top = store.search(llm.embed(["React TypeScript"], kind="query")[0], 1, kind="resume")
        assert top[0].doc_id == b.id

        store.update_meta(b.id, {"x": 2})
        assert store.get_document(b.id).meta == {"x": 2}
        assert {d.id for d in store.list_documents("resume")} >= {a.id, b.id}
    finally:
        assert store.delete_document(a.id) and store.delete_document(b.id)
    assert store.get_document(a.id) is None
    assert store.search(query, 5, doc_id=a.id) == []
    assert store.delete_document(a.id) is False


def test_rejects_mismatched_embeddings():
    with pytest.raises(ValueError):
        MemoryStore().add_document("resume", "x", "t", {}, ["a", "b"], [[0.0]])


def test_file_store_survives_restart_and_rejects_other_models(tmp_path):
    from app.store import FileStore

    path = tmp_path / "data" / "store.json"
    llm = FakeLLM(dim=DIM)
    first = FileStore(str(path), "fake:rule-based:64:45")
    doc = first.add_document("resume", "cv", "Python FastAPI", {"a": 1}, ["Python FastAPI"], llm.embed(["Python FastAPI"]))
    first.update_meta(doc.id, {"a": 2})

    second = FileStore(str(path), "fake:rule-based:64:45")  # same model: data is back
    assert second.get_document(doc.id).meta == {"a": 2}
    assert second.search(llm.embed(["FastAPI"], kind="query")[0], 1)[0].doc_id == doc.id
    assert second.delete_document(doc.id)
    assert FileStore(str(path), "fake:rule-based:64:45").count_chunks() == 0

    first.add_document("resume", "cv2", "x", {}, ["x"], llm.embed(["x"]))
    other = FileStore(str(path), "gemini:gemini-embedding-001:768:45")  # other model: start empty
    assert other.list_documents() == [] and other.set_aside.endswith(".bak")
    assert not path.exists() and path.with_suffix(".bak").exists()


def test_corrupt_store_file_does_not_crash(tmp_path):
    from app.store import FileStore

    path = tmp_path / "store.json"
    path.write_text("{not json")
    assert FileStore(str(path), "sig").list_documents() == []
