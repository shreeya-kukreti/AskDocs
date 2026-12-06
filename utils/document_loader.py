from pathlib import Path
from typing import List

from langchain_core.documents import Document
from pypdf import PdfReader
from docx import Document as DocxDocument


def load_pdf(file_path: str) -> List[Document]:
    """Extract text page-by-page from a PDF."""

    documents = []
    reader = PdfReader(file_path)

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            documents.append(
                Document(
                    page_content=text.strip(),
                    metadata={
                        "source": Path(file_path).name,
                        "page": page_number,
                        "file_type": "PDF",
                    },
                )
            )

    return documents


def load_docx(file_path: str) -> List[Document]:
    """Extract text from a DOCX document."""

    doc = DocxDocument(file_path)

    paragraphs = [
        paragraph.text.strip()
        for paragraph in doc.paragraphs
        if paragraph.text.strip()
    ]

    text = "\n".join(paragraphs)

    if not text:
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "source": Path(file_path).name,
                "page": None,
                "file_type": "DOCX",
            },
        )
    ]


def load_txt(file_path: str) -> List[Document]:
    """Extract text from a TXT file."""

    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read().strip()

    if not text:
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "source": Path(file_path).name,
                "page": None,
                "file_type": "TXT",
            },
        )
    ]


def load_document(file_path: str) -> List[Document]:
    """Automatically select the correct loader."""

    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".docx":
        return load_docx(file_path)

    elif extension == ".txt":
        return load_txt(file_path)

    else:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            "Supported formats are PDF, DOCX and TXT."
        )