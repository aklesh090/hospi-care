"""Knowledge base loader, chunker, and Gemini-embedding / numpy similarity search (Section 6 F2)."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from app.config import BASE_DIR, get_settings
from app.providers.llm import GeminiLLMProvider

KB_DIR = BASE_DIR / "kb"
CACHE_PATH = KB_DIR / ".embeddings_cache.json"
UNKNOWN_KB_FALLBACK = "I don't have that information. Would you like me to connect you to our front desk?"

_STOPWORDS = {
    "a", "an", "and", "are", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "the", "to",
    "what", "when", "where", "which", "who", "will", "with", "you", "your",
    "hospicare", "multispeciality", "hospital", "mumbai",
}


@dataclass
class KBChunk:
    source: str
    section: str
    text: str


_INDEX_CACHE: dict[str, Any] = {}


def load_kb_chunks(kb_dir: Path | None = None) -> list[KBChunk]:
    """Load and split all kb/*.md files into section chunks."""
    root = kb_dir or KB_DIR
    chunks: list[KBChunk] = []
    for md_path in sorted(root.glob("*.md")):
        content = md_path.read_text(encoding="utf-8")
        doc_title = md_path.stem.replace("_", " ").title()
        current_section = doc_title
        current_lines: list[str] = []

        for line in content.splitlines():
            if line.startswith("# "):
                doc_title = line[2:].strip()
                current_section = doc_title
            elif line.startswith("## "):
                if current_lines:
                    body = "\n".join(current_lines).strip()
                    if body:
                        chunks.append(
                            KBChunk(
                                source=md_path.name,
                                section=current_section,
                                text=f"{doc_title} - {current_section}:\n{body}",
                            )
                        )
                    current_lines = []
                current_section = line[3:].strip()
            else:
                current_lines.append(line)

        if current_lines:
            body = "\n".join(current_lines).strip()
            if body:
                chunks.append(
                    KBChunk(
                        source=md_path.name,
                        section=current_section,
                        text=f"{doc_title} - {current_section}:\n{body}",
                    )
                )
    return chunks


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    out = []
    for t in tokens:
        if t in _STOPWORDS or len(t) <= 1:
            continue
        if t.endswith("s") and len(t) > 3:
            t = t[:-1]
        out.append(t)
    return out


def _lexical_score(query: str, chunk_text: str) -> float:
    """Offline fallback similarity score calibrated to KB_MIN_SCORE=0.55."""
    q_tokens = _tokenize(query)
    c_tokens = _tokenize(chunk_text)
    if not q_tokens or not c_tokens:
        return 0.0
    q_set = set(q_tokens)
    c_set = set(c_tokens)
    overlap = q_set & c_set
    if not overlap:
        return 0.0
    # Query coverage weighted heavily so direct KB questions score >0.65 while out-of-KB queries score <0.35
    recall = len(overlap) / len(q_set)
    jaccard = len(overlap) / len(q_set | c_set)
    return round(float(0.85 * recall + 0.15 * jaccard), 4)


def _chunks_hash(chunks: list[KBChunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.source.encode("utf-8"))
        h.update(c.text.encode("utf-8"))
    return h.hexdigest()[:16]


def _get_gemini_embeddings(
    chunks: list[KBChunk],
    api_key: str,
    cache_path: Path = CACHE_PATH,
) -> np.ndarray:
    digest = _chunks_hash(chunks)
    if _INDEX_CACHE.get("hash") == digest and "matrix" in _INDEX_CACHE:
        return _INDEX_CACHE["matrix"]

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("hash") == digest and len(cached.get("vectors", [])) == len(chunks):
                mat = np.array(cached["vectors"], dtype=np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
                mat = mat / norms
                _INDEX_CACHE["hash"] = digest
                _INDEX_CACHE["matrix"] = mat
                return mat
        except Exception:
            pass

    provider = GeminiLLMProvider(api_key=api_key, default_model="")
    vectors = provider.embed_texts([c.text for c in chunks])
    mat = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    mat = mat / norms

    try:
        cache_path.write_text(
            json.dumps({"hash": digest, "vectors": mat.tolist()}),
            encoding="utf-8",
        )
    except Exception:
        pass

    _INDEX_CACHE["hash"] = digest
    _INDEX_CACHE["matrix"] = mat
    return mat


def search_kb(
    query: str,
    *,
    top_k: int = 3,
    min_score: float | None = None,
    kb_dir: Path | None = None,
    force_offline: bool = False,
) -> dict[str, Any]:
    """Retrieve top-k KB chunks with similarity score and enforce KB_MIN_SCORE threshold."""
    settings = get_settings()
    threshold = min_score if min_score is not None else settings.kb_min_score
    chunks = load_kb_chunks(kb_dir=kb_dir)
    if not chunks:
        return {
            "status": "ok",
            "code": "KB_LOW_CONFIDENCE",
            "data": {
                "query": query,
                "best_score": 0.0,
                "min_score": threshold,
                "grounded": False,
                "fallback_message": UNKNOWN_KB_FALLBACK,
                "chunks": [],
            },
        }

    scored: list[tuple[float, KBChunk]] = []
    use_gemini = (
        settings.llm_provider.strip().lower() == "gemini"
        and bool(settings.gemini_api_key)
        and not force_offline
        and not _INDEX_CACHE.get("gemini_disabled")
    )

    if use_gemini:
        try:
            mat = _get_gemini_embeddings(chunks, settings.gemini_api_key)
            provider = GeminiLLMProvider(api_key=settings.gemini_api_key, default_model="")
            q_vec = np.array(provider.embed_texts([query])[0], dtype=np.float32)
            q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-12)
            sims = mat @ q_vec
            scored = [(float(sims[i]), chunks[i]) for i in range(len(chunks))]
        except Exception:
            _INDEX_CACHE["gemini_disabled"] = True
            use_gemini = False

    if not use_gemini:
        scored = [(_lexical_score(query, c.text), c) for c in chunks]

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top = scored[:top_k]
    best_score = round(top[0][0], 4) if top else 0.0
    grounded = best_score >= threshold

    return {
        "status": "ok",
        "code": "KB_MATCH" if grounded else "KB_LOW_CONFIDENCE",
        "data": {
            "query": query,
            "best_score": best_score,
            "min_score": threshold,
            "grounded": grounded,
            "fallback_message": None if grounded else UNKNOWN_KB_FALLBACK,
            "chunks": [
                {
                    "source": c.source,
                    "section": c.section,
                    "text": c.text,
                    "score": round(score, 4),
                }
                for score, c in top
            ]
            if grounded
            else [],
        },
    }
