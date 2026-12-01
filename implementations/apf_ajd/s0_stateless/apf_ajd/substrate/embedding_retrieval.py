"""Local, cached semantic retrieval for repository-level localization."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import threading
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

from .repository import list_files, read_text_file


INDEX_VERSION = "1"
CHUNK_CHARS = 1_600
CHUNK_TOP_K = 100
FILE_TOP_K = 20
EMBED_BATCH_SIZE = 32
_INDEX_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_INDEX_LOCK = threading.RLock()


class OllamaEmbeddingClient:
    """Small stdlib-only client for Ollama's local /api/embed endpoint."""

    def __init__(
        self,
        model: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float | None = None,
        prefix_mode: str | None = None,
    ):
        self.model = model or os.environ.get("APF_AJD_EMBEDDING_MODEL", "embeddinggemma:300m")
        self.base_url = (base_url or os.environ.get("APF_AJD_EMBEDDING_BASE_URL", "http://localhost:11434/api")).rstrip("/")
        self.timeout = float(timeout if timeout is not None else os.environ.get("APF_AJD_EMBEDDING_TIMEOUT", "300"))
        self.prefix_mode = (prefix_mode or os.environ.get("APF_AJD_EMBEDDING_PREFIX_MODE", "embeddinggemma")).strip().lower()

    def _format(self, text: str, role: str) -> str:
        if self.prefix_mode in {"", "none", "off"}:
            return text
        if self.prefix_mode == "embeddinggemma":
            if role == "query":
                return f"task: code retrieval | query: {text}"
            title, separator, content = text.partition("\n")
            if not separator:
                title, content = "none", text
            return f"title: {title} | text: {content}"
        raise ValueError("APF_AJD_EMBEDDING_PREFIX_MODE must be 'embeddinggemma' or 'none'")

    def embed(self, texts: list[str], *, role: str) -> list[list[float]]:
        if not texts:
            return []
        formatted = [self._format(text, role) for text in texts]
        request_body = json.dumps({
            "model": self.model,
            "input": formatted,
            "truncate": True,
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/embed",
            data=request_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[-1200:]
            raise RuntimeError(
                f"Ollama embedding request failed ({exc.code}). Check that Ollama is running, "
                f"the model '{self.model}' is installed (ollama pull {self.model}), and "
                f"APF_AJD_EMBEDDING_BASE_URL points to /api. Details: {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Cannot reach local Ollama embeddings at {self.base_url}/embed: {exc}. "
                f"Start Ollama and pull the embedding model with 'ollama pull {self.model}'."
            ) from exc
        embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise RuntimeError("Ollama returned an unexpected embedding count")
        vectors: list[list[float]] = []
        for vector in embeddings:
            if not isinstance(vector, list) or not vector:
                raise RuntimeError("Ollama returned an empty or invalid embedding vector")
            try:
                vectors.append([float(value) for value in vector])
            except (TypeError, ValueError) as exc:
                raise RuntimeError("Ollama returned a non-numeric embedding vector") from exc
        dimensions = len(vectors[0])
        if any(len(vector) != dimensions for vector in vectors):
            raise RuntimeError("Ollama returned embedding vectors with inconsistent dimensions")
        return vectors


def _is_test_path(relative_path: str) -> bool:
    parts = relative_path.lower().split("/")
    return any(
        part.startswith("test") or part.endswith("_test.py")
        for part in parts
    )


def _split_code(text: str, *, chunk_chars: int = CHUNK_CHARS) -> list[str]:
    """Split source near line boundaries with no overlap, as in Agentless defaults."""
    if not text.strip():
        return []
    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_chars, length)
        if end < length:
            boundary = text.rfind("\n", start + int(chunk_chars * 0.65), end)
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start = end
    return chunks


def _cache_identity(repo_id: str, base_commit: str, embedder: OllamaEmbeddingClient) -> tuple[str, dict[str, str]]:
    identity = {
        "index_version": INDEX_VERSION,
        "repo_id": repo_id,
        "base_commit": base_commit,
        "embedding_model": embedder.model,
        "prefix_mode": embedder.prefix_mode,
        "chunk_chars": str(CHUNK_CHARS),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), identity


def _cache_path(cache_root: Path, key: str) -> Path:
    return cache_root / f"{key}.json.gz"


def _load_persisted_index(path: Path, identity: dict[str, str]) -> dict[str, Any] | None:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            index = json.load(stream)
    except (OSError, EOFError, json.JSONDecodeError):
        return None
    if not isinstance(index, dict) or index.get("identity") != identity:
        return None
    chunks = index.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        return None
    dimensions = index.get("dimensions")
    if not isinstance(dimensions, int) or dimensions <= 0:
        return None
    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("path"), str)
        or not isinstance(item.get("embedding"), list)
        or len(item["embedding"]) != dimensions
        for item in chunks
    ):
        return None
    return index


def _write_persisted_index(path: Path, index: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=6) as stream:
        json.dump(index, stream, ensure_ascii=False, separators=(",", ":"))
    temporary.replace(path)


def _get_or_build_index(
    repo_root: Path,
    *,
    repo_id: str,
    base_commit: str,
    cache_root: Path,
    embedder: OllamaEmbeddingClient,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], bool]:
    key, identity = _cache_identity(repo_id, base_commit, embedder)
    with _INDEX_LOCK:
        if key in _INDEX_CACHE:
            _INDEX_CACHE.move_to_end(key)
            return _INDEX_CACHE[key], True

    path = _cache_path(cache_root, key)
    index = _load_persisted_index(path, identity) if path.is_file() else None
    if index is not None:
        with _INDEX_LOCK:
            _INDEX_CACHE[key] = index
            _INDEX_CACHE.move_to_end(key)
            while len(_INDEX_CACHE) > 2:
                _INDEX_CACHE.popitem(last=False)
        return index, True

    records = list_files(repo_root, suffixes={".py"}, max_files=100_000)
    eligible = [record for record in records if not _is_test_path(record.path)]
    chunks: list[dict[str, Any]] = []
    for record in eligible:
        try:
            source = read_text_file(repo_root, record.path, max_bytes=1_000_000)
        except (OSError, ValueError, UnicodeDecodeError):
            continue
        for chunk_number, content in enumerate(_split_code(source)):
            chunks.append({
                "path": record.path,
                "chunk": chunk_number,
                "text": content,
                "preview": content[:360],
            })

    if not chunks:
        raise RuntimeError("No eligible Python source chunks found for semantic localization")

    if progress:
        progress({"phase": "embedding_index", "message": f"로컬 임베딩 생성: {len(eligible)}개 소스 파일, {len(chunks)}개 코드 청크"})
    vectors: list[list[float]] = []
    for offset in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[offset:offset + EMBED_BATCH_SIZE]
        embedded = embedder.embed([f"{item['path']}\n{item['text']}" for item in batch], role="document")
        vectors.extend(embedded)
        if progress and (offset == 0 or offset + EMBED_BATCH_SIZE >= len(chunks) or offset // EMBED_BATCH_SIZE % 10 == 0):
            progress({
                "phase": "embedding_index",
                "message": f"임베딩 인덱스 작성 {min(offset + len(batch), len(chunks))}/{len(chunks)} 청크",
            })

    index = {
        "identity": identity,
        "excluded_test_file_count": len(records) - len(eligible),
        "eligible_file_count": len(eligible),
        "indexed_file_count": len({item["path"] for item in chunks}),
        "chunk_count": len(chunks),
        "dimensions": len(vectors[0]),
        "chunks": [
            {key: value for key, value in chunk.items() if key != "text"} | {"embedding": vector}
            for chunk, vector in zip(chunks, vectors)
        ],
    }
    _write_persisted_index(path, index)
    with _INDEX_LOCK:
        _INDEX_CACHE[key] = index
        _INDEX_CACHE.move_to_end(key)
        while len(_INDEX_CACHE) > 2:
            _INDEX_CACHE.popitem(last=False)
    return index, False


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Query and document embeddings have different dimensions")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def retrieve_candidate_files(
    repo_root: str | Path,
    *,
    repo_id: str,
    base_commit: str,
    issue: str,
    cache_root: str | Path,
    embedder: OllamaEmbeddingClient | None = None,
    file_top_k: int = FILE_TOP_K,
    chunk_top_k: int = CHUNK_TOP_K,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Return ranked files from top chunk hits and an auditable retrieval report."""
    embedding_client = embedder or OllamaEmbeddingClient()
    cache_dir = Path(cache_root).expanduser().resolve()
    index, cache_hit = _get_or_build_index(
        Path(repo_root).resolve(strict=True),
        repo_id=repo_id,
        base_commit=base_commit,
        cache_root=cache_dir,
        embedder=embedding_client,
        progress=progress,
    )
    query_vector = embedding_client.embed([issue], role="query")[0]
    ranked_chunks = sorted(
        (
            (_cosine(query_vector, item["embedding"]), item)
            for item in index["chunks"]
        ),
        key=lambda pair: (-pair[0], pair[1]["path"], pair[1]["chunk"]),
    )[:chunk_top_k]
    ranked_files: list[dict[str, Any]] = []
    seen: set[str] = set()
    for score, chunk in ranked_chunks:
        path = chunk["path"]
        if path in seen:
            continue
        seen.add(path)
        ranked_files.append({
            "path": path,
            "rank": len(ranked_files) + 1,
            "score": round(score, 6),
            "best_chunk": chunk["chunk"],
            "evidence_excerpt": chunk["preview"],
        })
        if len(ranked_files) >= file_top_k:
            break

    cache_key, _ = _cache_identity(repo_id, base_commit, embedding_client)
    return {
        "candidate_files": ranked_files,
        "report": {
            "method": "ollama_embedding_cosine",
            "embedding_model": embedding_client.model,
            "prefix_mode": embedding_client.prefix_mode,
            "index_cache_hit": cache_hit,
            "index_cache_key": cache_key,
            "excluded_test_file_count": index["excluded_test_file_count"],
            "eligible_file_count": index["eligible_file_count"],
            "indexed_file_count": index["indexed_file_count"],
            "chunk_count": index["chunk_count"],
            "vector_dimensions": index["dimensions"],
            "chunk_top_k": chunk_top_k,
            "file_top_k": file_top_k,
            "returned_file_count": len(ranked_files),
            "ranked_files": ranked_files,
        },
    }
