# JD Match Agent

An agentic RAG service that ranks resumes against a job description and shows the evidence for every judgement.

Built with FastAPI, LangGraph and Postgres + pgvector. See [SPEC.md](SPEC.md) for the design.

![Ranking three sample resumes against a backend internship](docs/demo.gif)

*Recorded on the synthetic sample dataset in offline mode.*

## What it does

- Extracts must-have and nice-to-have requirements from a job post
- Searches each resume for evidence of each requirement
- Rewrites the search and tries again when the evidence is weak
- Scores each resume from 0 to 100 and names the best one
- Lists missing keywords and suggested edits, and quotes the resume sentence behind each grade
- Gives only partial credit for a skill that is named in a skills list but not shown in any project or job

## Run it

### Option A: Windows, two double-clicks

Needs Python 3.11 or newer.

1. Run `setup_project.cmd`. It creates `.venv`, installs dependencies, and runs the test suite.
2. Double-click `run_app.cmd`. Your browser opens http://localhost:8000.

To use Gemini, double-click `set_gemini_key.cmd` and paste your key when asked (see below).

### Option B: Docker (database included)

Needs Docker Desktop.

```
docker compose up --build
```

Open http://localhost:8000. API docs are at http://localhost:8000/docs.

### Option C: Python only (no database)

Needs Python 3.11 or newer. Uploads are saved to `data/store.json`, so they survive a restart.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (macOS / Linux)
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

## Choose the model

The app starts in offline mode with a rule-based stand-in model. It needs no key and is good for trying the flow.

To use Gemini:

1. Create a free API key at https://aistudio.google.com.
2. Copy `.env.example` to `.env`.
3. Set `GEMINI_API_KEY`.
4. Check that `GEMINI_CHAT_MODEL` and `GEMINI_EMBED_MODEL` are current model names. Google retires model names, and an old one fails with "404 NOT_FOUND". The defaults (`gemini-3.5-flash-lite`, `gemini-embedding-001`) worked on 5 Dec 2026.
5. On the free tier, keep `GEMINI_MIN_INTERVAL=4`. It spaces calls 4 seconds apart to stay under the per-minute limit.

Resume text is sent to Google when Gemini is on.

## Try it with the sample data

The `sample_data` folder has three synthetic resumes and three sample job posts. Upload the resumes in the UI, paste a job post, and click "Rank resumes".

## Tests

```
pytest
```

To include the Postgres store, point `TEST_DATABASE_URL` at a database that has pgvector:

```
TEST_DATABASE_URL=postgresql://user:pass@localhost:5432/dbname pytest
```

## Evaluation

```
python -m evals.run_eval
```

Results on the sample data (5 Dec 2026):

| Metric | Offline provider | Gemini |
|---|---|---|
| Retrieval hit@1, same wording (10 cases) | 1.00 | 1.00 |
| Retrieval hit@1, paraphrased (6 cases) | 0.33 | 0.83 |
| Retrieval MRR, paraphrased | 0.56 | 0.92 |
| Ranking top-1 accuracy (3 jobs) | 1.00 | 1.00 |
| Requirement status accuracy (9 cases) | 1.00 | 1.00 |
| Time per match, p50 / p95 | 6 ms / 12 ms | 41 s / 50 s |

Gemini run: chat model `gemini-3.5-flash-lite`, embedding model `gemini-embedding-001`, free tier.

How to read this:

- `sample_data/` is a small synthetic fixture set, so the 1.00 scores on exact-wording queries are a baseline regression check.
- The paraphrased rows are the useful ones. Word matching finds the right chunk first in 2 of 6 cases; Gemini embeddings find it in 5 of 6.
- The Gemini time includes a deliberate 4-second wait before every API call (`GEMINI_MIN_INTERVAL=4`) to stay inside the free-tier rate limit. A match makes up to 7 calls, so most of the 41 seconds is waiting, not model time. The time without pacing has not been measured.

## Real resumes

`python -m evals.run_my_match` scores every file in `my_data/resumes` against every job in `my_data/jobs` and writes `my_data/results.md`. The `my_data` and `data` folders are in `.gitignore` because they hold personal documents.

## Design

Warm paper background, near-black ink, and one signal red that only marks a gap. Headings, labels and numbers use a typewriter face (Courier Prime); anything you read at length uses Inter Tight.

![The result screen](docs/screenshot.png)

## Project layout

```
app/
  main.py     API routes
  graph.py    LangGraph agent and service layer
  llm.py      Gemini and offline providers
  store.py    pgvector and in-memory stores
  text.py     file parsing, tokenising, chunking
  config.py   settings
  ui.html     single-page UI
evals/        labelled cases and eval script
tests/        pytest suite
sample_data/  synthetic resumes and job descriptions
docs/         demo GIF and screenshot
.github/      CI: tests against a real pgvector database on every push
```
