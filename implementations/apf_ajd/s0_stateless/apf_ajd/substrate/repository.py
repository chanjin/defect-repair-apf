"""Read-only repository inspection for APF T1.

No cloning, checkout, or mutation is performed here. Worktree creation and
lifecycle belong to the Maintainer's workspace service.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .ast_tools import ParseResult, parse_python_source


DEFAULT_IGNORES = {
    ".git", ".hg", ".svn", ".venv", "venv", "__pycache__",
    "node_modules", "dist", "build", ".tox", ".mypy_cache", ".pytest_cache",
}


@dataclass(frozen=True)
class FileRecord:
    path: str
    size_bytes: int
    language: str | None


@dataclass(frozen=True)
class PythonFileAnalysis:
    path: str
    parse_result: ParseResult

    def to_dict(self) -> dict[str, object]:
        return {"path": self.path, **self.parse_result.to_dict()}


def _language(path: Path) -> str | None:
    return {".py": "python", ".pyi": "python"}.get(path.suffix.lower())


def _inside(root: Path, target: Path) -> bool:
    try:
        target.relative_to(root)
        return True
    except ValueError:
        return False


def list_files(
    repo_root: str | Path,
    *,
    ignore_dirs: set[str] | None = None,
    suffixes: set[str] | None = None,
    max_files: int = 100_000,
) -> list[FileRecord]:
    """Return a stable, repository-relative file listing without following links."""
    root = Path(repo_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(str(root))

    ignored = DEFAULT_IGNORES if ignore_dirs is None else ignore_dirs
    results: list[FileRecord] = []
    for current, dirs, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        dirs[:] = sorted(
            d for d in dirs
            if d not in ignored and not (current_path / d).is_symlink()
        )
        for name in sorted(files):
            path = current_path / name
            if path.is_symlink() or not _inside(root, path.resolve()):
                continue
            if suffixes is not None and path.suffix.lower() not in suffixes:
                continue
            stat = path.stat()
            results.append(
                FileRecord(path.relative_to(root).as_posix(), stat.st_size, _language(path))
            )
            if len(results) > max_files:
                raise ValueError(f"Repository exceeds max_files={max_files}")
    return results


def build_repository_tree(
    repo_root: str | Path,
    *,
    repo_name: str | None = None,
    suffixes: set[str] | None = None,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Build a stable, compact, hierarchical source-file tree for localization.

    The tree follows the Agentless representation: directories and source-file
    paths are shown, while file contents are omitted. Large trees are cut only
    at line boundaries; the result reports truncation and the exact visible
    paths so an LLM proposal can be validated against what it actually saw.
    By default the complete source-file tree is returned; set max_chars only
    when a caller explicitly wants a bounded preview.
    """
    if max_chars is not None and max_chars < 256:
        raise ValueError("max_chars must be at least 256")
    root = Path(repo_root).resolve(strict=True)
    name = repo_name or root.name
    records = list_files(root, suffixes=suffixes or {".py"})
    paths = [record.path for record in records]

    nested: dict[str, Any] = {}
    for relative_path in paths:
        parts = Path(relative_path).parts
        node = nested
        for directory in parts[:-1]:
            node = node.setdefault(directory, {})
        node[parts[-1]] = None

    entries: list[tuple[str, str | None]] = [(f"{name}/", None)]

    def append_children(node: dict[str, Any], depth: int, parent: tuple[str, ...]) -> None:
        directories = sorted(key for key, value in node.items() if isinstance(value, dict))
        files = sorted(key for key, value in node.items() if value is None)
        for child in directories:
            entries.append((f"{'  ' * depth}{child}/", None))
            append_children(node[child], depth + 1, (*parent, child))
        for child in files:
            relative_path = Path(*parent, child).as_posix()
            entries.append((f"{'  ' * depth}{child}", relative_path))

    append_children(nested, 1, ())
    full_tree = "\n".join(line for line, _ in entries)
    truncated = False
    if max_chars is not None and len(full_tree) > max_chars:
        visible_entries = []
        used_chars = 0
        for entry in entries:
            line, _ = entry
            line_size = len(line) + (1 if visible_entries else 0)
            if used_chars + line_size > max_chars:
                break
            visible_entries.append(entry)
            used_chars += line_size
        visible_paths = [path for _, path in visible_entries if path is not None]
        truncated = len(visible_paths) < len(paths)
        marker = f"... [tree truncated: {len(paths) - len(visible_paths)} of {len(paths)} files omitted]"
        tree_text = "\n".join([*(line for line, _ in visible_entries), marker])
    else:
        visible_paths = paths
        tree_text = full_tree
    return {
        "format": "hierarchical_source_tree",
        "root": name,
        "suffixes": sorted(suffixes or {".py"}),
        "file_count": len(paths),
        "visible_file_count": len(visible_paths),
        "truncated": truncated,
        "max_chars": max_chars,
        "tree_chars": len(tree_text),
        "tree": tree_text,
        "visible_paths": visible_paths,
    }


def read_text_file(repo_root: str | Path, relative_path: str, *, max_bytes: int = 1_000_000) -> str:
    """Read a UTF-8 file beneath the repository root, rejecting traversal/symlinks."""
    root = Path(repo_root).resolve(strict=True)
    candidate = Path(relative_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("Repository path must be relative and cannot traverse parents")
    target = root / candidate
    if target.is_symlink() or not _inside(root, target.resolve(strict=True)):
        raise ValueError("Repository path resolves outside the repository")
    if not target.is_file():
        raise FileNotFoundError(str(candidate))
    if target.stat().st_size > max_bytes:
        raise ValueError(f"File exceeds max_bytes={max_bytes}")
    return target.read_text(encoding="utf-8")


def analyze_python_files(
    repo_root: str | Path,
    paths: list[str] | None = None,
    *,
    max_file_bytes: int = 1_000_000,
) -> list[PythonFileAnalysis]:
    """Extract AST structure for selected files, or all Python files in the repo."""
    if paths is None:
        paths = [record.path for record in list_files(repo_root, suffixes={".py", ".pyi"})]
    analyses = []
    for relative_path in sorted(set(paths)):
        source = read_text_file(repo_root, relative_path, max_bytes=max_file_bytes)
        analyses.append(PythonFileAnalysis(relative_path, parse_python_source(source)))
    return analyses
