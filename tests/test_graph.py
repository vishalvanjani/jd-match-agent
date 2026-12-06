from pathlib import Path

from app.graph import Matcher
from app.llm import FakeLLM
from app.store import MemoryStore

DATA = Path(__file__).resolve().parent.parent / "sample_data"

JOB = """Backend Intern

Requirements
- Python with FastAPI
- PostgreSQL schema design

Nice to have
- Kubernetes
"""
RESUME = "Built a FastAPI service in Python.\n\nDesigned the Postgres schema for it."


def test_match_scores_requirements_with_evidence(matcher):
    job = matcher.ingest("job", "Backend Intern", JOB)
    resume = matcher.ingest("resume", "cv.txt", RESUME)
    result = matcher.match(job.id, resume.id)

    by_text = {r["text"]: r for r in result["requirements"]}
    assert by_text["Python with FastAPI"]["status"] == "met"
    assert by_text["PostgreSQL schema design"]["status"] == "met"  # Postgres == PostgreSQL
    assert by_text["Kubernetes"]["status"] == "missing"
    assert by_text["Kubernetes"]["priority"] == "nice"
    assert result["missing_keywords"] == ["kubernetes"]
    assert result["must_met"] == "2/2" and result["nice_met"] == "0/1"
    assert 60 < result["score"] < 100
    assert by_text["Python with FastAPI"]["evidence"][0]["chunk_id"].startswith(resume.id)
    assert result["suggested_edits"]


def test_requirements_are_cached_on_the_job(matcher):
    job = matcher.ingest("job", "Backend Intern", JOB)
    resume = matcher.ingest("resume", "cv.txt", RESUME)
    first = matcher.match(job.id, resume.id)
    second = matcher.match(job.id, resume.id)
    assert "extracted" in first["trace"][0]
    assert "cached" in second["trace"][0]
    assert first["score"] == second["score"]


class FlakyGrader(FakeLLM):
    """Grades low on the first round and high after a rewrite."""

    def __init__(self, dim):
        super().__init__(dim)
        self.grade_calls, self.rewrites = 0, []

    def grade(self, items):
        self.grade_calls += 1
        score = 0.1 if self.grade_calls == 1 else 0.9
        return [{"score": score, "reason": f"round {self.grade_calls}"} for _ in items]

    def rewrite_queries(self, requirements):
        self.rewrites.append(list(requirements))
        return [r + " synonyms" for r in requirements]


def test_weak_evidence_triggers_one_rewrite_loop(settings):
    llm = FlakyGrader(settings.embed_dim)
    m = Matcher(MemoryStore(), llm, settings)
    job = m.ingest("job", "Backend Intern", JOB)
    resume = m.ingest("resume", "cv.txt", RESUME)
    result = m.match(job.id, resume.id)
    assert llm.grade_calls == 2 and len(llm.rewrites) == 1
    assert result["retries_used"] == 1
    assert all(r["status"] == "met" for r in result["requirements"])
    assert any(step.startswith("rewrite") for step in result["trace"])


class AlwaysWeak(FakeLLM):
    def grade(self, items):
        return [{"score": 0.0, "reason": "none"} for _ in items]


def test_loop_stops_at_max_retries(settings):
    settings.max_retries = 2
    m = Matcher(MemoryStore(), AlwaysWeak(settings.embed_dim), settings)
    job = m.ingest("job", "Backend Intern", JOB)
    resume = m.ingest("resume", "cv.txt", RESUME)
    result = m.match(job.id, resume.id)
    assert result["retries_used"] == 2
    assert result["score"] == 0.0


def test_sample_data_ranks_the_expected_resume_first(matcher):
    for p in sorted((DATA / "resumes").glob("*.txt")):
        matcher.ingest("resume", p.name, p.read_text(encoding="utf-8"))
    expected = {
        "backend_intern.txt": "resume_backend.txt",
        "ai_evals_intern.txt": "resume_ml.txt",
        "qa_automation_intern.txt": "resume_frontend_qa.txt",
    }
    for job_file, best in expected.items():
        job = matcher.ingest("job", job_file, (DATA / "jobs" / job_file).read_text(encoding="utf-8"))
        assert matcher.match_job(job.id)["best_resume"] == best


def test_ask_returns_cited_answer(matcher):
    matcher.ingest("resume", "cv.txt", RESUME)
    out = matcher.ask("Which database schema was designed?")
    assert "Postgres" in out["answer"] and "[" in out["answer"]
    assert out["citations"][0]["doc_name"] == "cv.txt"


def test_skill_named_but_not_shown_is_only_partial(matcher):
    job = matcher.ingest("job", "AI Intern", "AI Intern\n\nRequirements\n- RAG pipelines\n- Docker\n")
    listed = matcher.ingest("resume", "listed.txt", "Skills\nPython, RAG Pipelines, Docker, Kubernetes\n\nProject\nBuilt a billing dashboard in React.")
    shown = matcher.ingest("resume", "shown.txt", "Project\nBuilt RAG pipelines over support tickets and shipped them with Docker.")
    ranked = matcher.match_job(job.id)
    by_name = {r["resume_name"]: r for r in ranked["results"]}
    assert ranked["best_resume"] == "shown.txt"
    assert [q["status"] for q in by_name["shown.txt"]["requirements"]] == ["met", "met"]
    assert [q["status"] for q in by_name["listed.txt"]["requirements"]] == ["partial", "partial"]
    assert "Listed as a skill only" in by_name["listed.txt"]["requirements"][0]["reason"]
    assert by_name["shown.txt"]["requirements"][0]["evidence"][0]["quote"].startswith("Built RAG pipelines")


class Quoter(FakeLLM):
    """Returns one real quote and one invented quote, like a model might."""

    def grade(self, items):
        return [
            {"score": 0.9, "reason": "shown", "quote": "Built a FastAPI service in Python."},
            {"score": 0.9, "reason": "shown", "quote": "Ran Postgres for ten million users."},
            {"score": 0.0, "reason": "none", "quote": ""},
        ]


def test_model_quote_is_used_only_when_the_resume_contains_it(settings):
    m = Matcher(MemoryStore(), Quoter(settings.embed_dim), settings)
    job = m.ingest("job", "Backend Intern", JOB)
    resume = m.ingest("resume", "cv.txt", RESUME)
    reqs = m.match(job.id, resume.id)["requirements"]
    assert reqs[0]["quote"] == "Built a FastAPI service in Python."
    assert reqs[1]["quote"] == "Designed the Postgres schema for it."  # invented quote replaced
