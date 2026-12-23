import pytest

from rag.loaders import load_file
from rag.pdf_utils import clean_text


def test_load_text_file(tmp_path):
    file = tmp_path / "note.txt"
    file.write_text("Bonjour\nla commune", encoding="utf-8")
    sections = load_file(file)
    assert sections == [{"text": "Bonjour\nla commune", "page": 0}]


def test_load_markdown_file(tmp_path):
    file = tmp_path / "guide.md"
    file.write_text("# Titre\nContenu", encoding="utf-8")
    assert load_file(file)[0]["text"].startswith("# Titre")


def test_extension_is_case_insensitive(tmp_path):
    file = tmp_path / "NOTE.TXT"
    file.write_text("texte", encoding="utf-8")
    assert load_file(file)[0]["text"] == "texte"


def test_unsupported_file_raises_error(tmp_path):
    file = tmp_path / "photo.png"
    file.write_bytes(b"fake")
    with pytest.raises(ValueError, match="non supporté"):
        load_file(file)


def test_clean_text_removes_page_numbers_and_empty_lines():
    raw = "  \n -\n20\n - \n\nChapitre III\nArticle 20 \n"
    assert clean_text(raw) == "Chapitre III\nArticle 20"