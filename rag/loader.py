"""Document loader for plain text and markdown files."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from typing import Protocol, Sequence


@dataclass
class Document:
    """A loaded document with raw content and metadata."""
    content: str
    source: Path | str
    doc_type: str = "unknown"

    def __post_init__(self) -> None:
        if isinstance(self.source, Path):
            self.doc_type = self.source.suffix.lstrip(".")


class Loader(Protocol):
    """Protocol for document loaders."""
    def load(self, path: Path) -> Sequence[Document]: ...


def load_txt_or_md(file_path: Path) -> list[Document]:
    """
    Load a .txt or .md file, strip boilerplate, and return a Document.

    Cleaning steps:
      - Normalize line endings
      - Collapse excessive blank lines
      - Strip trailing whitespace per line
      - Remove common markdown noise (excess headings markers, etc.)
    """
    suffix = file_path.suffix.lower()
    if suffix not in (".txt", ".md"):
        raise ValueError(f"Unsupported file type: {suffix}. Expected .txt or .md")

    raw = file_path.read_text(encoding="utf-8")

    # Normalize line endings
    text = raw.replace("\r\n", "\n").replace("\r", "\n")

    # Strip trailing / leading whitespace per line
    lines = [line.rstrip() for line in text.splitlines()]

    # Collapse 3+ consecutive blank lines into 2
    cleaned_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if line == "":
            blank_run += 1
        else:
            blank_run = 0
        if blank_run <= 2:
            cleaned_lines.append(line)

    content = "\n".join(cleaned_lines).strip()

    if not content:
        raise ValueError(f"File {file_path} resolved to empty content after cleaning")

    return [
        Document(
            content=content,
            source=file_path,
            doc_type=suffix.lstrip("."),
        )
    ]


def load_directory(root: Path, suffixes: tuple[str, ...] = (".txt", ".md")) -> list[Document]:
    """Recursively load all matching files from a directory."""
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in suffixes:
            try:
                docs.extend(load_txt_or_md(path))
            except Exception as exc:
                # Skip unreadable files rather than failing the whole batch
                import logging
                logging.getLogger("app").warning(
                    f"Skipping {path}: {exc}",
                    extra={"event": "loader_skip", "path": str(path)},
                )
    return docs
