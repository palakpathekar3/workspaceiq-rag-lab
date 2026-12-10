from pathlib import Path
from dataclasses import dataclass

from src.config import DOCUMENTS_DIR


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    content: str
    source: str


def load_documents(
    directory: Path = DOCUMENTS_DIR
) -> list[Document]:

    directory = Path(directory)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    documents = []

    for path in sorted(directory.glob("*.txt")):

        text = path.read_text(
            encoding="utf-8"
        ).strip()

        if not text:
            continue

        lines = text.splitlines()

        if len(lines) < 3:
            raise ValueError(
                f"Invalid document: {path.name}"
            )

        doc_id = lines[0].split(
            ":", 1
        )[-1].strip()

        title = lines[1].split(
            ":", 1
        )[-1].strip()

        content = "\n".join(
            lines[2:]
        ).strip()

        if not doc_id or not title or not content:
            raise ValueError(
                f"Missing document fields: {path.name}"
            )

        documents.append(
            Document(
                doc_id=doc_id,
                title=title,
                content=content,
                source=path.name
            )
        )

    if not documents:
        raise ValueError("No documents found.")

    return documents
