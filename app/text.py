"""Text helpers: file parsing, tokenising and chunking."""
from __future__ import annotations

import io
import re

STOPWORDS = frozenset(
    """a an and are as at be by for from has have in into is it its of on or that the to with will
    you your we our their they this these those can able using use used such including etc plus
    strong good solid experience experienced knowledge understanding familiarity familiar working
    work ability skills skill must should nice bonus preferred required requirements candidate
    intern internship role team well years year least one two more than who what when how any
    all also both either not but if then about over under very build building built
    exposure small development system systems writing clear features""".split()
)

# Map common variants onto one token so "Postgres" and "PostgreSQL" compare equal.
CANONICAL = {
    "postgres": "postgresql",
    "psql": "postgresql",
    "js": "javascript",
    "ts": "typescript",
    "reactjs": "react",
    "nodejs": "node",
    "evals": "eval",
    "evaluation": "eval",
    "evaluations": "eval",
    "evaluating": "eval",
    "llms": "llm",
    "apis": "api",
    "tests": "test",
    "testing": "test",
    "tested": "test",
    "automated": "automation",
    "automate": "automation",
    "containers": "docker",
    "dockerised": "docker",
    "dockerized": "docker",
    "k8s": "kubernetes",
    "ml": "machine-learning",
    "sklearn": "scikit-learn",
}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.\-/]*[a-z0-9+#]|[a-z0-9]")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens with stopwords removed and light normalisation."""
    out: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower().replace("machine learning", "machine-learning")):
        tok = raw.strip(".-/")
        if not tok or tok in STOPWORDS:
            continue
        tok = CANONICAL.get(tok, tok)
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = CANONICAL.get(tok[:-1], tok[:-1])
        if tok and tok not in STOPWORDS:
            out.append(tok)
    return out


def surface_keywords(text: str, limit: int = 8) -> list[str]:
    """Distinct meaningful words from `text`, in their original spelling.

    `tokenize` stems words for matching ("kubernetes" -> "kubernete"), which is
    fine for comparison but wrong to show to a person.
    """
    seen: set[str] = set()
    out: list[str] = []
    for word in re.split(r"[\s,;:()]+", text.replace("machine learning", "machine-learning")):
        word = word.strip(".-/'\"")
        toks = tokenize(word)
        if len(toks) != 1 or toks[0] in seen:
            continue
        seen.add(toks[0])
        out.append(word.lower())
        if len(out) >= limit:
            break
    return out


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def is_skill_list(line: str) -> bool:
    """True for a line that only names skills, such as "Python, Java, SQL, Docker".

    A line that describes work ("Built REST APIs for users, cabs and bookings")
    has long comma-separated parts, so it does not count.
    """
    body = line.split(":", 1)[1] if ":" in line[:40] else line
    parts = [p.strip() for p in re.split(r"[,;|]", body) if p.strip()]
    if len(parts) < 3:
        return False
    return sum(len(p.split()) for p in parts) / len(parts) <= 3.0


def split_evidence(texts: list[str]) -> tuple[str, str]:
    """Split evidence into (text that describes work, text that only lists skills)."""
    described: list[str] = []
    listed: list[str] = []
    for text in texts:
        for line in text.splitlines():
            if line.strip():
                (listed if is_skill_list(line) else described).append(line.strip())
    return "\n".join(described), "\n".join(listed)


def best_quote(requirement: str, keywords: list[str], chunk: str, limit: int = 280) -> str:
    """The sentence in `chunk` that best supports the requirement.

    A sentence that describes work outranks a line that only lists skills.
    Returns an empty string when no sentence shares a word with the requirement.
    """
    wanted = set(tokenize(requirement + " " + " ".join(keywords)))
    best: tuple[float, str] | None = None
    for sentence in _SENTENCE_SPLIT.split(chunk):
        sentence = sentence.strip()
        if len(sentence) < 8:
            continue
        overlap = len(wanted & set(tokenize(sentence)))
        if not overlap:
            continue
        # A line that only names skills counts half as much as one that describes work.
        rank = overlap * (0.5 if is_skill_list(sentence) else 1.0)
        if best is None or rank > best[0]:
            best = (rank, sentence)
    return _clip(best[1], limit) if best else ""


def _clip(quote: str, limit: int) -> str:
    return quote if len(quote) <= limit else quote[: limit - 1].rstrip() + "\u2026"


def verified_quote(quote: str, evidence: str, limit: int = 280) -> str:
    """Return `quote` only if it really appears in `evidence` (ignoring spacing and case).

    A model can misquote. Showing a sentence the resume does not contain would
    be worse than showing none, so anything that cannot be found is dropped.
    """
    def squash(t: str) -> str:
        return " ".join(t.split()).lower()

    quote = " ".join(str(quote).split()).strip("\"'\u201c\u201d ")
    if len(quote) < 8 or squash(quote) not in squash(evidence):
        return ""
    return _clip(quote, limit)


_BULLET = re.compile(r"^\s*(?:[\u2022\u25e6\u25aa\u25cf\u25a0\u2023\u2043\u00b7\u007f\uf0b7\uf0a7]|[-*\u2013]\s)\s*")


def normalize_text(text: str, unwrap: bool = False) -> str:
    """Tidy extracted text so that each line holds one statement.

    Bullet symbols are removed and each bullet starts its own line. With
    `unwrap` (used for PDFs, which break lines at the page width) a line is
    joined to the one before it when that line ran to the full width without
    ending a sentence, or when the new line starts in lower case.
    """
    raw = [line.rstrip() for line in text.replace("\r", "").split("\n")]
    lengths = sorted(len(line) for line in raw if line.strip())
    width = lengths[int(0.9 * (len(lengths) - 1))] if lengths else 0
    out: list[str] = []
    prev_raw = ""
    for line in raw:
        stripped = line.strip()
        if not stripped:
            out.append("")
            prev_raw = ""
            continue
        is_bullet = bool(_BULLET.match(line))
        body = _BULLET.sub("", line).strip() if is_bullet else stripped
        if not body:
            continue
        joins = (
            unwrap and not is_bullet and out and out[-1]
            and out[-1][-1] not in ".!?"
            and (body[0].islower() or len(prev_raw) >= 0.75 * width)
        )
        if joins:
            out[-1] += " " + body
        else:
            out.append(body)
        prev_raw = line
    return "\n".join(out).strip()


def extract_text(filename: str, data: bytes) -> str:
    """Return plain text from a PDF, DOCX, TXT or MD upload."""
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [normalize_text(page.extract_text() or "", unwrap=True) for page in reader.pages]
        return "\n\n".join(p for p in pages if p)
    if name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(dict.fromkeys(cells)))
        return normalize_text("\n".join(parts))
    if name.endswith((".txt", ".md")):
        return normalize_text(data.decode("utf-8", errors="replace"))
    raise ValueError(f"Unsupported file type: {filename}. Use PDF, DOCX, TXT or MD.")


def chunk_text(text: str, chunk_words: int = 45, overlap: int = 10) -> list[str]:
    """Pack paragraphs into chunks of roughly `chunk_words` words.

    Paragraph boundaries are kept where possible because a resume bullet or a
    project block is the natural unit of evidence. A paragraph longer than the
    limit is split at line ends. Only a single line longer than the limit is
    split with a sliding window that overlaps by `overlap` words.
    """
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    overlap = max(0, min(overlap, chunk_words - 1))
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append("\n".join(current))
            current, current_len = [], 0

    def add(unit: str) -> None:
        nonlocal current_len
        words = unit.split()
        if len(words) > chunk_words:  # one very long line: sliding word windows
            flush()
            step = chunk_words - overlap
            for start in range(0, len(words), step):
                chunks.append(" ".join(words[start : start + chunk_words]))
                if start + chunk_words >= len(words):
                    break
            return
        if current_len + len(words) > chunk_words:
            flush()
        current.append(unit)
        current_len += len(words)

    for para in paragraphs:
        if len(para.split()) <= chunk_words:
            add(para)
        else:  # keep whole lines (one statement each) together
            for line in para.splitlines():
                if line.strip():
                    add(line.strip())
    flush()
    return chunks
