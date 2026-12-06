"""The matching agent, as a LangGraph state machine.

    load_requirements -> retrieve -> grade --(weak evidence, retries left)--> rewrite
                                       |                                        |
                                       |                 <----------------------+
                                       v
                                     score -> recommend -> END

The loop is the "agentic" part: when the first search finds weak evidence for a
requirement, the agent rewrites the query for that requirement only, searches
again and re-grades, keeping whichever round scored higher.
"""
from __future__ import annotations

import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import Settings
from .llm import LLM
from .store import Store
from .text import best_quote, tokenize, verified_quote


class MatchState(TypedDict, total=False):
    job_id: str
    resume_id: str
    requirements: list[dict]      # [{text, priority, keywords}]
    queries: dict[int, str]       # requirement index -> current search query
    pending: list[int]            # requirement indices to (re)retrieve and grade
    evidence: dict[int, list[dict]]
    grades: dict[int, dict]
    attempts: int
    result: dict
    trace: Annotated[list[str], operator.add]


def status_for(score: float, met_threshold: float) -> str:
    if score >= met_threshold:
        return "met"
    if score >= met_threshold / 2:
        return "partial"
    return "missing"


def build_graph(store: Store, llm: LLM, settings: Settings):
    def load_requirements(state: MatchState) -> dict:
        job = store.get_document(state["job_id"])
        reqs = job.meta.get("requirements")
        source = "cached"
        if not reqs:
            reqs = llm.extract_requirements(job.text)
            store.update_meta(job.id, {**job.meta, "requirements": reqs})
            source = "extracted"
        return {
            "requirements": reqs,
            "queries": {i: r["text"] for i, r in enumerate(reqs)},
            "pending": list(range(len(reqs))),
            "evidence": {},
            "grades": {},
            "attempts": 0,
            "trace": [f"requirements: {len(reqs)} ({source})"],
        }

    def retrieve(state: MatchState) -> dict:
        pending = state["pending"]
        evidence = dict(state["evidence"])
        if pending:
            vectors = llm.embed([state["queries"][i] for i in pending], kind="query")
            for i, vec in zip(pending, vectors):
                hits = store.search(vec, settings.top_k, doc_id=state["resume_id"])
                # Keep earlier hits too, so a retry adds evidence instead of replacing it.
                merged = {h["chunk_id"]: h for h in evidence.get(i, [])}
                for hit in hits:
                    merged.setdefault(hit.chunk_id, hit.as_dict())
                evidence[i] = sorted(merged.values(), key=lambda h: -h["score"])
        return {"evidence": evidence, "trace": [f"retrieve: {len(pending)} requirement(s)"]}

    def grade(state: MatchState) -> dict:
        pending = state["pending"]
        reqs = state["requirements"]
        grades = dict(state["grades"])
        if pending:
            items = [
                {
                    "requirement": reqs[i]["text"],
                    "keywords": reqs[i].get("keywords", []),
                    "evidence": [h["text"] for h in state["evidence"].get(i, [])],
                }
                for i in pending
            ]
            for i, new in zip(pending, llm.grade(items)):
                old = grades.get(i)
                if old is None or new["score"] > old["score"]:
                    grades[i] = new
        weak = [i for i in pending if grades[i]["score"] < settings.met_threshold]
        return {
            "grades": grades,
            "pending": weak,
            "trace": [f"grade: {len(pending) - len(weak)} met, {len(weak)} weak"],
        }

    def route_after_grade(state: MatchState) -> str:
        if state["pending"] and state["attempts"] < settings.max_retries:
            return "rewrite"
        return "score"

    def rewrite(state: MatchState) -> dict:
        pending = state["pending"]
        new_queries = llm.rewrite_queries([state["requirements"][i]["text"] for i in pending])
        queries = dict(state["queries"])
        for i, query in zip(pending, new_queries):
            queries[i] = query
        return {
            "queries": queries,
            "attempts": state["attempts"] + 1,
            "trace": [f"rewrite: {len(pending)} query(ies), attempt {state['attempts'] + 1}"],
        }

    def score(state: MatchState) -> dict:
        resume = store.get_document(state["resume_id"])
        resume_tokens = set(tokenize(resume.text))
        rows, total, earned = [], 0.0, 0.0

        def evidence_text(i: int) -> str:
            return "\n".join(h["text"] for h in state["evidence"].get(i, []))

        counts = {p: {"met": 0, "total": 0} for p in ("must", "nice")}
        for i, req in enumerate(state["requirements"]):
            g = state["grades"].get(i, {"score": 0.0, "reason": "Not graded."})
            status = status_for(g["score"], settings.met_threshold)
            priority = req.get("priority", "must")
            weight = 1.0 if priority == "must" else settings.nice_weight
            total += weight
            earned += weight * g["score"]
            counts[priority]["total"] += 1
            counts[priority]["met"] += status == "met"
            missing = []
            if status != "met":
                for kw in req.get("keywords", []):
                    kw_tokens = tokenize(kw)
                    if kw_tokens and not all(t in resume_tokens for t in kw_tokens):
                        missing.append(kw)
            rows.append(
                {
                    "text": req["text"],
                    "priority": priority,
                    "status": status,
                    "score": g["score"],
                    "reason": g["reason"],
                    "missing_keywords": missing,
                    # The model's own quote if it is really in the resume, else a word-overlap pick.
                    "quote": verified_quote(g.get("quote", ""), evidence_text(i))
                    or best_quote(req["text"], req.get("keywords", []), evidence_text(i)),
                    "evidence": [
                        {
                            "chunk_id": h["chunk_id"],
                            "score": h["score"],
                            "quote": best_quote(req["text"], req.get("keywords", []), h["text"]),
                            "text": h["text"][:400],
                        }
                        for h in state["evidence"].get(i, [])[: settings.top_k]
                    ],
                }
            )
        missing_keywords = list(dict.fromkeys(k for r in rows for k in r["missing_keywords"]))
        result = {
            "resume_id": resume.id,
            "resume_name": resume.name,
            "score": round(100 * earned / total, 1) if total else 0.0,
            "must_met": f'{counts["must"]["met"]}/{counts["must"]["total"]}',
            "nice_met": f'{counts["nice"]["met"]}/{counts["nice"]["total"]}',
            "missing_keywords": missing_keywords,
            "requirements": rows,
            "retries_used": state["attempts"],
        }
        return {"result": result, "trace": [f"score: {result['score']}"]}

    def recommend(state: MatchState) -> dict:
        job = store.get_document(state["job_id"])
        result = dict(state["result"])
        slim = lambda r: {  # noqa: E731
            "text": r["text"], "priority": r["priority"], "status": r["status"],
            "score": r["score"], "missing_keywords": r["missing_keywords"],
        }
        met = [slim(r) for r in result["requirements"] if r["status"] == "met"]
        gaps = [slim(r) for r in result["requirements"] if r["status"] != "met"]
        gaps.sort(key=lambda r: (r["priority"] != "must", r["score"]))
        result["suggested_edits"] = llm.suggest_edits(job.name, result["resume_name"], met, gaps)
        return {"result": result, "trace": ["recommend: done"]}

    graph = StateGraph(MatchState)
    graph.add_node("load_requirements", load_requirements)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("score", score)
    graph.add_node("recommend", recommend)
    graph.add_edge(START, "load_requirements")
    graph.add_edge("load_requirements", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", route_after_grade, {"rewrite": "rewrite", "score": "score"})
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("score", "recommend")
    graph.add_edge("recommend", END)
    return graph.compile()


class Matcher:
    """Service layer used by the API, the tests and the eval script."""

    def __init__(self, store: Store, llm: LLM, settings: Settings):
        self.store, self.llm, self.settings = store, llm, settings
        self._graph = build_graph(store, llm, settings)

    def ingest(self, kind: str, name: str, text: str, meta: dict | None = None):
        text = text.strip()
        if not text:
            raise ValueError("The document has no readable text.")
        from .text import chunk_text

        chunks = chunk_text(text, self.settings.chunk_words, self.settings.chunk_overlap)
        embeddings = self.llm.embed(chunks, kind="document")
        return self.store.add_document(kind, name, text, meta or {}, chunks, embeddings)

    def match(self, job_id: str, resume_id: str) -> dict:
        start = time.perf_counter()
        # Each resume takes at most 2 + 3 * max_retries steps after loading.
        final = self._graph.invoke(
            {"job_id": job_id, "resume_id": resume_id, "trace": []},
            {"recursion_limit": 10 + 4 * self.settings.max_retries},
        )
        result = final["result"]
        result["trace"] = final["trace"]
        result["latency_ms"] = round(1000 * (time.perf_counter() - start), 1)
        return result

    def match_job(self, job_id: str, resume_ids: list[str] | None = None) -> dict:
        job = self.store.get_document(job_id)
        if job is None or job.kind != "job":
            raise KeyError(f"No job with id {job_id}")
        if resume_ids:
            resumes = []
            for rid in resume_ids:
                doc = self.store.get_document(rid)
                if doc is None or doc.kind != "resume":
                    raise KeyError(f"No resume with id {rid}")
                resumes.append(doc)
        else:
            resumes = self.store.list_documents("resume")
        results = [self.match(job_id, r.id) for r in resumes]
        results.sort(key=lambda r: (-r["score"], r["resume_name"]))
        return {
            "job_id": job.id,
            "job_name": job.name,
            "best_resume": results[0]["resume_name"] if results else None,
            "results": results,
        }

    def ask(self, question: str, kind: str | None = None, k: int | None = None) -> dict:
        start = time.perf_counter()
        vec = self.llm.embed([question], kind="query")[0]
        hits = [h.as_dict() for h in self.store.search(vec, k or self.settings.top_k + 2, kind=kind)]
        return {
            "answer": self.llm.answer(question, hits),
            "citations": [
                {"n": i, "doc_name": h["doc_name"], "chunk_id": h["chunk_id"],
                 "score": h["score"], "text": h["text"][:400]}
                for i, h in enumerate(hits, start=1)
            ],
            "latency_ms": round(1000 * (time.perf_counter() - start), 1),
        }
