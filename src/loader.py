from __future__ import annotations

import logging
from pathlib import Path

from src.models import Document
from src.text_utils import clean_text

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt"}


def _extract_title(text: str, filename: str) -> str:
    """Takes the first non-empty line as the title, otherwise the filename."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return filename


def load_documents(directory: str | Path) -> list[Document]:
    """Loads all supported documents from a directory.

    Args:
        directory: path to the knowledge base folder.

    Returns:
        List of Documents, sorted by filename.

    Raises:
        RuntimeError: if no supported files are found in the directory.
    """
    dir_path = Path(directory)

    if not dir_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {dir_path}")

    documents: list[Document] = []

    for file_path in sorted(dir_path.iterdir()):
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            raw_text = file_path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Failed to read %s: %s", file_path.name, exc)
            continue

        if not raw_text.strip():
            logger.warning("File is empty, skipping: %s", file_path.name)
            continue

        cleaned = clean_text(raw_text)
        title = _extract_title(cleaned, file_path.name)
        doc_id = file_path.stem

        documents.append(
            Document(
                id=doc_id,
                filename=file_path.name,
                title=title,
                raw_text=raw_text,
                cleaned_text=cleaned,
            )
        )

    if not documents:
        raise RuntimeError(
            f"No supported files found in {dir_path} "
            f"({', '.join(SUPPORTED_EXTENSIONS)})"
        )

    logger.info("Loaded %d documents from %s", len(documents), dir_path)
    return documents
