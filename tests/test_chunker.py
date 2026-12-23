from rag.chunker import chunk_document, is_title, split_by_size


# --- is_title ---------------------------------------------------------------

def test_article_lines_are_titles():
    assert is_title("Article 21")
    assert is_title("Article premier")
    assert is_title("Article 16 bis")


def test_sentence_starting_with_article_is_not_a_title():
    assert not is_title("article 39 ci-dessus, le salarié peut demander")


def test_chapter_and_markdown_titles():
    assert is_title("Chapitre III : Des obligations du salarié et de l'employeur")
    assert is_title("## 1. Copie intégrale d'acte de naissance")


def test_normal_line_is_not_a_title():
    assert not is_title("Les déchets doivent être déposés dans des sacs fermés.")


# --- split_by_size ----------------------------------------------------------

def test_split_by_size_respects_max_size():
    lines = [f"Ligne {i} avec du texte." for i in range(100)]
    pieces = split_by_size(lines, max_size=200, overlap_lines=1)
    assert len(pieces) > 1
    assert all(len(p) <= 200 for p in pieces)


def test_split_by_size_overlap_repeats_last_line():
    lines = [f"Ligne {i} avec du texte." for i in range(100)]
    pieces = split_by_size(lines, max_size=200, overlap_lines=1)
    last_line_of_first = pieces[0].splitlines()[-1]
    first_line_of_second = pieces[1].splitlines()[0]
    assert last_line_of_first == first_line_of_second


# --- chunk_document ---------------------------------------------------------

ARRETE = """Arrêté municipal n° 15/2026
Chapitre III : Sanctions
Article 6
Toute infraction est passible d'une amende de 200 à 1 000 dirhams.
Article 7
Les agents constatent les infractions."""


def test_one_chunk_per_article_plus_header():
    chunks = chunk_document([{"text": ARRETE, "page": 0}])
    titles = [c["title"] for c in chunks]
    assert titles == ["", "Article 6", "Article 7"]  # chapter alone is skipped


def test_chunk_text_contains_chapter_and_title():
    chunks = chunk_document([{"text": ARRETE, "page": 0}])
    article_6 = chunks[1]
    assert article_6["text"].startswith("Chapitre III : Sanctions – Article 6")
    assert "amende de 200" in article_6["text"]


def test_text_without_titles_gives_one_chunk():
    chunks = chunk_document([{"text": "Une note.\nSans aucun titre.", "page": 0}])
    assert len(chunks) == 1
    assert chunks[0]["title"] == ""


def test_article_spanning_two_pages_stays_together():
    sections = [
        {"text": "Article 20\nDébut de l'article", "page": 5},
        {"text": "suite de l'article sur la page suivante", "page": 6},
    ]
    chunks = chunk_document(sections)
    assert len(chunks) == 1
    assert chunks[0]["page"] == 5
    assert "suite de l'article" in chunks[0]["text"]