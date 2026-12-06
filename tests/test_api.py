import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.test_graph import JOB, RESUME


@pytest.fixture
def client(matcher):
    app.state.matcher = matcher
    with TestClient(app) as c:
        yield c
    app.state.matcher = None


def test_full_flow(client):
    assert client.get("/health").json()["llm_provider"] == "fake"
    assert "JD Match" in client.get("/").text

    up = client.post("/resumes", files={"file": ("cv.txt", RESUME.encode(), "text/plain")})
    assert up.status_code == 201
    client.post("/resumes/text", json={"name": "other.txt", "text": "React and TypeScript frontend work."})
    job = client.post("/jobs", json={"title": "Backend Intern", "company": "Acme", "text": JOB}).json()
    assert job["name"] == "Backend Intern @ Acme"

    ranked = client.post("/match", json={"job_id": job["id"]}).json()
    assert ranked["best_resume"] == "cv.txt"
    assert [r["resume_name"] for r in ranked["results"]] == ["cv.txt", "other.txt"]

    grid = client.post("/match/grid", json={}).json()["grid"]
    assert grid[0]["best_resume"] == "cv.txt" and set(grid[0]["scores"]) == {"cv.txt", "other.txt"}

    answer = client.post("/ask", json={"question": "Who used FastAPI?", "kind": "resume"}).json()
    assert answer["citations"]

    assert client.delete(f"/documents/{up.json()['id']}").status_code == 204
    assert client.get("/health").json()["resumes"] == 1


def test_errors(client):
    assert client.post("/match", json={"job_id": "nope"}).status_code == 404
    assert client.post("/resumes", files={"file": ("cv.exe", b"x", "application/octet-stream")}).status_code == 415
    assert client.post("/resumes", files={"file": ("cv.txt", b"   ", "text/plain")}).status_code == 422
    assert client.post("/jobs", json={"title": "", "text": "x"}).status_code == 422
    assert client.delete("/documents/nope").status_code == 404
    job = client.post("/jobs", json={"title": "T", "text": JOB}).json()
    assert client.post("/match", json={"job_id": job["id"], "resume_ids": ["nope"]}).status_code == 404
    # A resume id is not a valid job id.
    cv = client.post("/resumes/text", json={"name": "cv", "text": RESUME}).json()
    assert client.post("/match", json={"job_id": cv["id"]}).status_code == 404
