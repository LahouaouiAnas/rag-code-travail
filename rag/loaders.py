from pathlib import Path

import docx
from rag.pdf_utils import extract_pages, clean_text


def load_pdf(path):
    """Read a PDF: one section per page."""
    return [{"text": clean_text(text), "page": number}
            for number, text in extract_pages(path)]


def load_docx(path):
    """Read a Word file (.docx): one section (no pages in Word)."""
    document = docx.Document(path)
    text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
    return [{"text": text, "page": 0}]


def load_text(path):
    """Read a text file (.txt, .md): one section."""
    text = Path(path).read_text(encoding="utf-8")
    return [{"text": text, "page": 0}]


# Which loader for which extension
LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_text,
    ".md": load_text,
}


def load_file(path):
    """Read any supported file and return [{"text", "page"}, ...]."""
    extension = Path(path).suffix.lower()
    if extension not in LOADERS:
        raise ValueError(f"Type de fichier non supporté : {extension}")
    return LOADERS[extension](path)


if __name__ == "__main__":
    import sys
    sections = load_file(sys.argv[1])
    print("Sections :", len(sections))
    print(sections[0]["text"][:300])

