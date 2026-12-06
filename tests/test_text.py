import io

import pytest

from app.text import chunk_text, extract_text, tokenize


def test_tokenize_normalises_variants():
    assert tokenize("Postgres and PostgreSQL") == ["postgresql", "postgresql"]
    assert "c++" in tokenize("C++ and Node.js")
    assert "machine-learning" in tokenize("Machine Learning models")


def test_chunks_keep_paragraphs_and_respect_limit():
    text = "\n\n".join(" ".join(f"w{p}_{i}" for i in range(20)) for p in range(5))
    chunks = chunk_text(text, chunk_words=45, overlap=10)
    assert len(chunks) == 3
    assert all(len(c.split()) <= 45 for c in chunks)
    assert " ".join(chunks).split() == text.split()  # nothing lost or repeated


def test_long_paragraph_uses_overlapping_windows():
    words = [f"w{i}" for i in range(100)]
    chunks = chunk_text(" ".join(words), chunk_words=40, overlap=10)
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    assert chunks[-1].split()[-1] == "w99"


def test_empty_text_gives_no_chunks():
    assert chunk_text("  \n\n ") == []


def test_extract_docx_and_reject_unknown_type():
    from docx import Document

    doc = Document()
    doc.add_paragraph("Built a FastAPI service")
    buf = io.BytesIO()
    doc.save(buf)
    assert "FastAPI" in extract_text("cv.docx", buf.getvalue())
    with pytest.raises(ValueError):
        extract_text("cv.exe", b"x")


def test_skill_list_lines_are_told_apart_from_work():
    from app.text import is_skill_list, split_evidence

    assert is_skill_list("Languages: Python, Java, C/C++, JavaScript, SQL")
    assert is_skill_list("RAG Pipelines, LLM Integration, PostgreSQL, MySQL")
    assert not is_skill_list("Built REST APIs to manage users, cabs, and bookings using Spring Boot")
    assert not is_skill_list("Designed the PostgreSQL schema with indexes.")
    described, listed = split_evidence(["Skills\nPython, Docker, Git\nBuilt a FastAPI service."])
    assert "FastAPI service" in described and "Docker" in listed and "Docker" not in described


def test_best_quote_prefers_the_sentence_that_shows_the_work():
    from app.text import best_quote

    chunk = "Skills\nPython, FastAPI, Docker, Git\nWrote unit tests. Packaged the service with Docker for deployment."
    assert best_quote("Docker for deployment", ["docker"], chunk) == "Packaged the service with Docker for deployment."
    assert best_quote("Kubernetes", ["kubernetes"], "Something else entirely here.") == ""
    assert len(best_quote("x", [], "word " * 200)) <= 280


def test_pdf_text_is_unwrapped_into_one_statement_per_line():
    from app.text import normalize_text

    wide = "• Built an end-to-end forecasting pipeline on ten years of market data using careful\npreprocessing and technical indicators to predict next-day returns."
    raw = "\n".join([
        "Projects",
        wide,
        "◦ Developed a prediction service with validation checks, model versioning, and all the",
        "deterministic inference you would expect.",
        "\x7f Short bullet.",
        "Education",
    ])
    assert normalize_text(raw, unwrap=True).split("\n") == [
        "Projects",
        "Built an end-to-end forecasting pipeline on ten years of market data using careful preprocessing and technical indicators to predict next-day returns.",
        "Developed a prediction service with validation checks, model versioning, and all the deterministic inference you would expect.",
        "Short bullet.",
        "Education",
    ]
    # Without unwrap only the bullet symbols go; line breaks stay.
    assert normalize_text("- one\n- two\nthree").split("\n") == ["one", "two", "three"]


def test_long_paragraph_is_chunked_at_line_ends():
    lines = [" ".join(f"l{n}w{i}" for i in range(20)) + "." for n in range(5)]
    chunks = chunk_text("\n".join(lines), chunk_words=45, overlap=10)
    assert len(chunks) == 3
    assert all(c.split("\n")[0] in lines for c in chunks)  # every chunk starts on a whole line


def test_model_quote_is_kept_only_if_it_is_in_the_resume():
    from app.text import verified_quote

    evidence = "Built a FastAPI service\nin Python.  Shipped it with Docker."
    assert verified_quote('"built a fastapi service in python."', evidence) == "built a fastapi service in python."
    assert verified_quote("Led a team of twelve engineers.", evidence) == ""
    assert verified_quote("", evidence) == ""
