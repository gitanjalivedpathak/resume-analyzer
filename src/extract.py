from pathlib import Path

import pdfplumber
from docx import Document


def extract_text_from_pdf(file_path):
    """Read every page of a PDF and join the text."""
    pages_text = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:  # scanned pages return None
                pages_text.append(text)
    return "\n".join(pages_text)


def extract_text_from_docx(file_path):
    """Read paragraphs and tables from a Word file."""
    doc = Document(file_path)
    parts = []

    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)

    # Many resumes put content inside tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)

    return "\n".join(parts)


def extract_text_from_txt(file_path):
    return Path(file_path).read_text(encoding="utf-8", errors="ignore")


def extract_text(file_path):
    """Detect the file type and return the raw text.

    Returns an empty string if nothing could be extracted
    (for example, a scanned image-only PDF).
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    try:
        if suffix == ".pdf":
            return extract_text_from_pdf(file_path)
        elif suffix == ".docx":
            return extract_text_from_docx(file_path)
        elif suffix == ".txt":
            return extract_text_from_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")
    except ValueError:
        raise
    except Exception as e:
        print(f"[ERROR] Could not read {file_path.name}: {e}")
        return ""