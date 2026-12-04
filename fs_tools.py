"""File system tools for the LLM-powered file assistant (Part A).

Four tools are exposed:

    read_file(filepath)                    -> dict   text + metadata from PDF / DOCX / TXT / MD
    list_files(directory, extension=None)  -> list   file metadata for one directory
    write_file(filepath, content)          -> dict   create or replace a text file
    search_in_file(filepath, keyword)      -> dict   case-insensitive search with context

Design notes
------------
* **Workspace sandbox.** Every path is resolved against one root directory
  (default: ``./workspace`` next to this file, override with ``FS_ASSISTANT_ROOT``).
  A path that escapes the root, through ``..``, an absolute path or a symlink, is
  rejected. The tools are driven by an LLM, so file access must be limited to the
  folder we chose and never reach things like a ``.env`` file.
* **Graceful errors.** ``read_file``, ``write_file`` and ``search_in_file`` never raise
  for expected problems. They return ``{"success": False, "error": ..., "error_type": ...}``
  so the LLM can read the error and recover. ``list_files`` has to return a list, so it
  raises :class:`ToolError` instead; the dispatcher in ``llm_file_assistant`` converts that
  into the same error dict.
* **Safe writes.** ``write_file`` only writes plain-text formats, never overwrites unless
  asked to, and writes atomically.
"""
from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- config
READABLE_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
TEXT_EXTENSIONS = {".txt", ".md"}
WRITABLE_EXTENSIONS = {".txt", ".md", ".json", ".csv"}

MAX_READ_BYTES = 10 * 1024 * 1024  # refuse to parse files larger than 10 MB
MAX_WRITE_CHARS = 1_000_000

DEFAULT_ROOT = Path(__file__).resolve().parent / "workspace"
_root_override: Path | None = None


# --------------------------------------------------------------------------- errors
class ToolError(Exception):
    """An expected, explainable failure (bad path, missing file, unsupported type...)."""

    error_type = "ToolError"

    def __init__(self, message: str, error_type: str | None = None):
        super().__init__(message)
        self.message = message
        if error_type:
            self.error_type = error_type


# --------------------------------------------------------------------------- root handling
def set_root(path: str | os.PathLike | None) -> Path:
    """Set (or reset with ``None``) the workspace root. Mainly used by tests."""
    global _root_override
    _root_override = Path(path).resolve() if path is not None else None
    return get_root()


def get_root() -> Path:
    """Return the resolved workspace root, creating it if it does not exist."""
    if _root_override is not None:
        root = _root_override
    else:
        configured = os.getenv("FS_ASSISTANT_ROOT")
        root = Path(configured).expanduser() if configured else DEFAULT_ROOT
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve(path: str) -> Path:
    """Resolve a user/LLM supplied path inside the workspace, or raise ToolError."""
    if not isinstance(path, str) or not path.strip():
        raise ToolError("Path must be a non-empty string.", "InvalidArgument")

    root = get_root()
    candidate = Path(path.strip())
    full = candidate if candidate.is_absolute() else root / candidate
    resolved = full.resolve()  # collapses '..' and follows symlinks

    if resolved != root and not resolved.is_relative_to(root):
        raise ToolError(
            f"Access denied: '{path}' is outside the workspace. "
            "Use a path relative to the workspace root, for example 'resumes/file.pdf'.",
            "PathOutsideWorkspace",
        )
    return resolved


def _relative(path: Path) -> str:
    """Path relative to the workspace root, with forward slashes (stable across OSes)."""
    rel = path.relative_to(get_root()).as_posix()
    return rel if rel != "." else "."


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat(timespec="seconds")


def _error(exc: ToolError) -> dict[str, Any]:
    return {"success": False, "error": exc.message, "error_type": exc.error_type}


# --------------------------------------------------------------------------- text extraction
def _read_text_file(path: Path) -> tuple[str, dict[str, Any]]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")  # never fails; good enough for old resume files
    return text, {"line_count": text.count("\n") + 1 if text else 0}


def _read_pdf(path: Path) -> tuple[str, dict[str, Any]]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ToolError("The PDF is password protected and cannot be read.", "ExtractionError")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except ToolError:
        raise
    except Exception as exc:  # parsers raise many different errors on damaged files
        raise ToolError(f"Could not parse the PDF: {exc}", "ExtractionError") from exc

    content = "\n\n".join(p for p in pages if p).strip()
    extra: dict[str, Any] = {"page_count": len(pages)}
    if not content:
        extra["warning"] = "No extractable text found. The PDF may be a scanned image."
    return content, extra


def _read_docx(path: Path) -> tuple[str, dict[str, Any]]:
    from docx import Document

    try:
        document = Document(str(path))
    except Exception as exc:  # not a zip, missing parts, damaged XML...
        raise ToolError(f"The file is not a valid .docx document: {exc}", "ExtractionError") from exc

    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:  # resumes often put sections in tables
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    content = "\n".join(parts).strip()
    extra: dict[str, Any] = {"paragraph_count": len(document.paragraphs), "table_count": len(document.tables)}
    if not content:
        extra["warning"] = "The document contains no text."
    return content, extra


def _extract(path: Path) -> tuple[str, dict[str, Any]]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _read_pdf(path)
    if ext == ".docx":
        return _read_docx(path)
    if ext in TEXT_EXTENSIONS:
        return _read_text_file(path)
    raise ToolError(
        f"Unsupported file type '{ext or '(none)'}'. Supported types: "
        + ", ".join(sorted(READABLE_EXTENSIONS)) + ".",
        "UnsupportedFileType",
    )


# --------------------------------------------------------------------------- tool 1
def read_file(filepath: str) -> dict[str, Any]:
    """Read a resume file (PDF, DOCX, TXT or MD) and return its text and metadata.

    Returns on success::

        {"success": True, "filepath": "resumes/a.pdf", "content": "...",
         "metadata": {"file_name", "file_type", "size_bytes", "modified",
                      "char_count", "word_count", ...type specific fields...}}

    Returns on failure: ``{"success": False, "error": "...", "error_type": "..."}``.
    """
    try:
        path = _resolve(filepath)
        if not path.exists():
            raise ToolError(f"File not found: '{filepath}'.", "FileNotFound")
        if not path.is_file():
            raise ToolError(f"'{filepath}' is a directory, not a file. Use list_files to see its contents.", "NotAFile")

        stat = path.stat()
        if stat.st_size > MAX_READ_BYTES:
            raise ToolError(
                f"File is too large ({stat.st_size:,} bytes; the limit is {MAX_READ_BYTES:,}).", "FileTooLarge"
            )

        content, extra = _extract(path)
        return {
            "success": True,
            "filepath": _relative(path),
            "content": content,
            "metadata": {
                "file_name": path.name,
                "file_type": path.suffix.lower().lstrip("."),
                "size_bytes": stat.st_size,
                "modified": _iso(stat.st_mtime),
                "char_count": len(content),
                "word_count": len(content.split()),
                **extra,
            },
        }
    except ToolError as exc:
        return _error(exc)
    except Exception as exc:  # last resort: never crash the assistant on a bad file
        logger.exception("Unexpected error reading %s", filepath)
        return {"success": False, "error": f"Unexpected error while reading the file: {exc}", "error_type": "UnexpectedError"}


# --------------------------------------------------------------------------- tool 2
def list_files(directory: str = ".", extension: str | None = None) -> list[dict[str, Any]]:
    """List the files in a directory (not recursive), optionally filtered by extension.

    ``extension`` may be written ``"pdf"``, ``".pdf"`` or ``".PDF"``. Hidden files are skipped.
    Each entry has ``name``, ``path``, ``extension``, ``size_bytes`` and ``modified``.

    Raises :class:`ToolError` if the directory is missing, is not a directory, or is
    outside the workspace.
    """
    path = _resolve(directory)
    if not path.exists():
        raise ToolError(f"Directory not found: '{directory}'.", "DirectoryNotFound")
    if not path.is_dir():
        raise ToolError(f"'{directory}' is a file, not a directory.", "NotADirectory")

    wanted: str | None = None
    if extension:
        wanted = "." + extension.strip().lstrip("*").lstrip(".").lower()

    entries: list[dict[str, Any]] = []
    for child in sorted(path.iterdir(), key=lambda p: p.name.lower()):
        if child.name.startswith(".") or not child.is_file():
            continue
        if wanted and child.suffix.lower() != wanted:
            continue
        stat = child.stat()
        entries.append(
            {
                "name": child.name,
                "path": _relative(child.resolve()),
                "extension": child.suffix.lower(),
                "size_bytes": stat.st_size,
                "modified": _iso(stat.st_mtime),
            }
        )
    return entries


# --------------------------------------------------------------------------- tool 3
def write_file(filepath: str, content: str, overwrite: bool = False) -> dict[str, Any]:
    """Write text to a file, creating parent directories as needed.

    Only plain-text formats can be written (.txt, .md, .json, .csv). An existing file is
    never replaced unless ``overwrite=True``. The file is written atomically, so a crash
    cannot leave a half-written file behind.
    """
    try:
        if not isinstance(content, str):
            raise ToolError("content must be a string.", "InvalidArgument")
        if len(content) > MAX_WRITE_CHARS:
            raise ToolError(f"Content is too large ({len(content):,} characters; limit {MAX_WRITE_CHARS:,}).", "ContentTooLarge")

        path = _resolve(filepath)
        if path.suffix.lower() not in WRITABLE_EXTENSIONS:
            raise ToolError(
                f"Cannot write '{path.suffix or '(no extension)'}' files. "
                f"Allowed types: {', '.join(sorted(WRITABLE_EXTENSIONS))}.",
                "UnsupportedFileType",
            )
        if path.is_dir():
            raise ToolError(f"'{filepath}' is a directory.", "NotAFile")

        existed = path.exists()
        if existed and not overwrite:
            raise ToolError(
                f"'{filepath}' already exists. Pass overwrite=true only if the user asked to replace it.",
                "FileExists",
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(content, encoding="utf-8")
        os.replace(temp, path)  # atomic on the same filesystem

        return {
            "success": True,
            "filepath": _relative(path),
            "bytes_written": len(content.encode("utf-8")),
            "created": not existed,
            "overwritten": existed,
        }
    except ToolError as exc:
        return _error(exc)
    except OSError as exc:
        return {"success": False, "error": f"Could not write the file: {exc}", "error_type": "WriteError"}


# --------------------------------------------------------------------------- tool 4
def search_in_file(
    filepath: str,
    keyword: str,
    context_chars: int = 100,
    max_matches: int = 20,
) -> dict[str, Any]:
    """Case-insensitively search a file for a keyword and return each match with context.

    A multi-word keyword matches across line breaks and repeated whitespace, which matters
    for PDFs where extracted text wraps lines unpredictably. At most ``max_matches`` matches
    are returned, but ``total_matches`` always reports the full count.
    """
    try:
        if not isinstance(keyword, str) or not keyword.strip():
            raise ToolError("keyword must be a non-empty string.", "InvalidArgument")
    except ToolError as exc:
        return _error(exc)

    result = read_file(filepath)
    if not result["success"]:
        return result

    content: str = result["content"]
    words = keyword.split()
    pattern = re.compile(r"\s+".join(re.escape(w) for w in words), re.IGNORECASE)

    matches: list[dict[str, Any]] = []
    total = 0
    for match in pattern.finditer(content):
        total += 1
        if len(matches) >= max_matches:
            continue
        start = max(0, match.start() - context_chars)
        end = min(len(content), match.end() + context_chars)
        snippet = " ".join(content[start:end].split())
        matches.append(
            {
                "match_number": total,
                "line_number": content.count("\n", 0, match.start()) + 1,
                "matched_text": " ".join(match.group(0).split()),
                "context": f"{'...' if start > 0 else ''}{snippet}{'...' if end < len(content) else ''}",
            }
        )

    return {
        "success": True,
        "filepath": result["filepath"],
        "keyword": keyword.strip(),
        "total_matches": total,
        "returned_matches": len(matches),
        "matches": matches,
    }
