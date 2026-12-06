# JD Match Agent: Project Spec

Version 0.1, 5 December 2026

## 1. Problem

A candidate with several resume versions applies to many roles. For each role they need to know:

- which resume version fits best
- which requirements the resume already proves, and where
- which requirements are weak or missing
- what to change before applying

Doing this by hand takes 15 to 30 minutes per role. Asking a chatbot gives a confident answer with no way to check it.

## 2. Goal

A small service that ranks resumes against a job description and shows the evidence for every judgement.

Success means:

- every "met" requirement points to the resume text that supports it
- the agent retries with a better search when the first search finds weak evidence
- quality and speed are measured by a script, not claimed
- one command starts the whole thing

## 3. Not in scope (v0.1)

- Fetching job posts from URLs (paste the text instead)
- User accounts or multi-user data separation
- Rewriting the resume file itself
- Applying to jobs

## 4. Users and main flow

One user: the candidate.

1. Upload resume files (PDF, DOCX, TXT, MD).
2. Paste a job description.
3. Click "Rank resumes".
4. Read the ranking, the per-requirement evidence, the missing keywords and the suggested edits.

## 5. Architecture

```
Browser UI / API client
        |
     FastAPI  (app/main.py)
        |
     Matcher  (app/graph.py)  ---- LLM provider (app/llm.py): Gemini or offline Fake
        |
   Vector store (app/store.py): Postgres + pgvector, or in-memory
```

| Part | Choice | Reason |
|---|---|---|
| API | FastAPI | Typed requests, automatic docs at `/docs` |
| Agent | LangGraph | The retry loop is an explicit graph, easy to test and explain |
| Storage | Postgres + pgvector, or a local JSON file | One database for documents and vectors; the file needs no setup |
| Model | Gemini (free tier) | One key covers embeddings and reasoning |
| Offline mode | Rule-based fake provider | Tests and evals run with no key and give the same result every time |

## 6. The agent

```
load_requirements -> retrieve -> grade --weak and retries left--> rewrite --+
                                   |                                        |
                                   |  <-------------------------------------+
                                   v
                                 score -> recommend
```

| Step | What it does |
|---|---|
| load_requirements | Extracts must-have and nice-to-have requirements from the job post. Cached on the job after the first run. |
| retrieve | Embeds each requirement and searches that resume's chunks. |
| grade | Scores 0 to 1 how well the retrieved text shows the requirement. A skill that is only named in a skills list gets partial credit at most (0.5 per keyword offline, a 0.4 cap with Gemini). |
| rewrite | For weak requirements only, writes a new query with synonyms and related tools. |
| score | Weighted coverage: must-have weight 1.0, nice-to-have 0.4. Output is 0 to 100. |
| recommend | Lists edits. Told never to suggest claiming a skill the resume does not show. |

Rules:

- A retry adds evidence to what was already found. It keeps the higher grade.
- Each grade shows one quoted resume sentence. With Gemini the model picks it, and the code keeps it only if that exact text is in the resume. Otherwise a word-overlap pick is used.
- PDF text is cleaned on upload: wrapped lines are rejoined and bullet symbols removed, so each line holds one statement.
- The loop stops after `MAX_RETRIES` rounds (default 1).
- Model calls are batched per resume: at most 2 + 2 x retries reasoning calls per resume, plus one extraction per job.

## 7. API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Simple web UI |
| GET | `/health` | Provider, store and document counts |
| POST | `/resumes` | Upload a resume file (max 5 MB) |
| POST | `/resumes/text` | Add a resume as text |
| POST | `/jobs` | Add a job description |
| GET | `/resumes`, `/jobs` | List stored documents |
| DELETE | `/documents/{id}` | Delete a document and its chunks |
| POST | `/match` | Rank resumes for one job, with evidence |
| POST | `/match/grid` | Score every job against every resume |
| POST | `/ask` | Free-form question with cited sources |

## 8. Data model

`documents`: id, kind (resume or job), name, body, meta (JSON), created_at

`chunks`: id, doc_id, ord, body, embedding (vector)

Chunking keeps paragraphs together up to 45 words, because a resume bullet is the natural unit of evidence.

## 9. Evaluation

`python -m evals.run_eval` reports:

| Metric | Meaning |
|---|---|
| Retrieval hit@1, hit@k, MRR | Did the search find the right chunk? Reported separately for same-wording and paraphrased queries. |
| Ranking top-1 accuracy | Did the expected resume come first? |
| Status accuracy | Do met / partial / missing labels match? |
| Latency p50 / p95 | Time per job-resume match |

The default fixture set covers `sample_data/` (3 jobs, 3 resumes, 16 retrieval cases, 9 status cases) to verify retrieval, ranking, and status grading end to end.

## 10. Known limits

- The fake provider matches on words. It misses paraphrases, as the eval shows.
- Skills-list detection is a line-shape rule (three or more short comma-separated items). An unusual resume layout can fool it.
- Without Postgres, uploads are kept in one JSON file. That suits one user, not many.
- The Gemini provider has been run live only on the sample data (see the README results).
- Default Gemini model names may be out of date. They are settings, not code.
- With a very large chunks table, a per-resume search through the HNSW index can return fewer than `TOP_K` rows. Not an issue at resume scale.
- No authentication. Do not expose a deployment that holds real resumes to the public internet.
- Resume text is sent to Google when the Gemini provider is on.

## 11. Next steps

1. Measure Gemini latency without the free-tier pacing.
2. Label 20 to 30 cases from real resumes and real job posts.
3. Add a second retrieval path (keyword search) and compare.
4. Deploy, then record a demo GIF and a short walkthrough video.
5. Add API-key auth before sharing a public link.
