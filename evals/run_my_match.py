"""Match every resume in my_data/resumes against every job in my_data/jobs.

    python -m evals.run_my_match

Writes my_data/results.json and my_data/results.md. The my_data folder is in
.gitignore because it holds personal documents.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.graph import Matcher
from app.llm import build_llm
from app.store import MemoryStore
from app.text import extract_text

ROOT = Path(__file__).resolve().parent.parent / "my_data"


def main() -> None:
    settings = Settings()
    matcher = Matcher(MemoryStore(), build_llm(settings), settings)
    for path in sorted((ROOT / "resumes").iterdir()):
        if path.suffix.lower() in (".pdf", ".docx", ".txt", ".md"):
            matcher.ingest("resume", path.stem, extract_text(path.name, path.read_bytes()))
    jobs = [
        matcher.ingest("job", path.stem, path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "jobs").glob("*.txt"))
    ]
    ranked = [matcher.match_job(job.id) for job in jobs]
    report = {
        "provider": matcher.llm.name,
        "chat_model": settings.gemini_chat_model if matcher.llm.name == "gemini" else None,
        "jobs": ranked,
    }
    (ROOT / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [f"# Match results ({matcher.llm.name})", ""]
    for job in ranked:
        lines += [f"## {job['job_name']}", "", "| Resume | Score | Must-haves met | Nice-to-haves met |", "|---|---|---|---|"]
        lines += [f"| {r['resume_name']} | {r['score']} | {r['must_met']} | {r['nice_met']} |" for r in job["results"]]
        best = job["results"][0]
        lines += ["", f"Best: **{best['resume_name']}**", "", "| Requirement | Status | Why |", "|---|---|---|"]
        lines += [f"| {q['text']} ({q['priority']}) | {q['status']} | {q['reason']} |" for q in best["requirements"]]
        lines += ["", "Suggested edits:"] + [f"- {e}" for e in best["suggested_edits"]] + [""]
    (ROOT / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("DONE")


if __name__ == "__main__":
    main()
