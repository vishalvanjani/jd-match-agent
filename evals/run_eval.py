"""Measure the pipeline on the labelled sample data.

    python -m evals.run_eval            # uses the provider from your settings
    LLM_PROVIDER=fake python -m evals.run_eval

Reports:
  * retrieval hit@1, hit@k and MRR  (did the search find the right chunk?)
  * ranking top-1 accuracy          (did the right resume come first?)
  * requirement status accuracy     (met / partial / missing vs. labels)
  * latency p50 / p95 per job-resume match
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from app.config import Settings
from app.graph import Matcher
from app.llm import build_llm
from app.store import MemoryStore

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "sample_data"


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def run(settings: Settings | None = None) -> dict:
    settings = settings or Settings()
    # Always evaluate on a fresh in-memory store so runs do not touch real data.
    matcher = Matcher(MemoryStore(), build_llm(settings), settings)
    labels = json.loads((Path(__file__).parent / "dataset.json").read_text(encoding="utf-8"))

    resumes = {
        p.name: matcher.ingest("resume", p.name, p.read_text(encoding="utf-8"))
        for p in sorted((DATA / "resumes").glob("*.txt"))
    }
    jobs = {
        p.name: matcher.ingest("job", p.name, p.read_text(encoding="utf-8"))
        for p in sorted((DATA / "jobs").glob("*.txt"))
    }

    # Retrieval
    k = settings.top_k
    ranks: list[int | None] = []
    for case in labels["retrieval"]:
        vec = matcher.llm.embed([case["query"]], kind="query")[0]
        hits = matcher.store.search(vec, k, doc_id=resumes[case["resume"]].id)
        rank = next((i for i, h in enumerate(hits, 1) if case["expect"].lower() in h.text.lower()), None)
        ranks.append(rank)
    def summarise(rs: list[int | None]) -> dict:
        n = len(rs)
        return {
            "cases": n,
            "hit_at_1": round(sum(r == 1 for r in rs) / n, 3),
            "hit_at_k": round(sum(r is not None for r in rs) / n, 3),
            "mrr": round(sum(1 / r for r in rs if r) / n, 3),
        }

    flags = [bool(c.get("paraphrase")) for c in labels["retrieval"]]
    retrieval = {
        "k": k,
        "chunks_per_resume": {name: sum(1 for _ in matcher.store.search(
            matcher.llm.embed(["x"], kind="query")[0], 10_000, doc_id=doc.id)) for name, doc in resumes.items()},
        # Queries copied from the job posts, so they share words with the resume.
        "same_wording": summarise([r for r, f in zip(ranks, flags) if not f]),
        # Queries reworded so they share few words with the resume.
        "paraphrased": summarise([r for r, f in zip(ranks, flags) if f]),
    }

    # Ranking, status and latency share the same match runs.
    latencies: list[float] = []
    results: dict[tuple[str, str], dict] = {}
    correct_top1 = 0
    for case in labels["ranking"]:
        ranked = matcher.match_job(jobs[case["job"]].id)
        for res in ranked["results"]:
            results[(case["job"], res["resume_name"])] = res
            latencies.append(res["latency_ms"])
        correct_top1 += ranked["best_resume"] == case["best_resume"]

    status_hits, status_misses = 0, []
    for case in labels["status"]:
        res = results[(case["job"], case["resume"])]
        row = next(r for r in res["requirements"] if case["requirement_contains"].lower() in r["text"].lower())
        if row["status"] == case["expect"]:
            status_hits += 1
        else:
            status_misses.append({**case, "got": row["status"], "score": row["score"]})

    return {
        "provider": matcher.llm.name,
        "retrieval": retrieval,
        "ranking": {
            "cases": len(labels["ranking"]),
            "top1_accuracy": round(correct_top1 / len(labels["ranking"]), 3),
        },
        "status": {
            "cases": len(labels["status"]),
            "accuracy": round(status_hits / len(labels["status"]), 3),
            "misses": status_misses,
        },
        "latency_ms": {
            "matches": len(latencies),
            "p50": round(statistics.median(latencies), 1),
            "p95": round(percentile(latencies, 95), 1),
        },
    }


if __name__ == "__main__":
    report = run()
    text = json.dumps(report, indent=2)
    (Path(__file__).parent / "results.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    sys.exit(0)
