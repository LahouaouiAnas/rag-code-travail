import re
from rag import config

# Article titles: "Article 12", "Article premier", "Art. 5", "Article 16 bis"
ARTICLE_RE = re.compile(r"^(article|art\.)\s+\S+", re.IGNORECASE)
# Big section titles: "Chapitre II : ...", "Titre I", "Section 3", "Livre II"
SECTION_RE = re.compile(r"^(chapitre|titre|section|livre)\s+\S+", re.IGNORECASE)
# Markdown titles: "# Title", "## 1. Title"
MARKDOWN_RE = re.compile(r"^#{1,6}\s+\S+")


def is_title(line):
    words = line.split()
    if MARKDOWN_RE.match(line):
        return True
    if ARTICLE_RE.match(line) and len(words) <= 3:
        return True
    if SECTION_RE.match(line) and len(words) <= 15:
        return True
    return False

def split_by_titles(sections):
    """Cut the document each time a title line appears."""
    blocks = []
    current = None
    section_title = ""  # last chapter/title seen
    for section in sections:
        for line in section["text"].splitlines():
            line = line.strip()
            if not line:
                continue
            if is_title(line):
                if current is not None:
                    blocks.append(current)
                title = line.lstrip("#").strip()
                if SECTION_RE.match(line):
                    section_title = title
                current = {"title": title, "section": section_title,
                           "page": section["page"], "lines": []}
            else:
                if current is None:  # text before the first title
                    current = {"title": "", "section": "", "page": section["page"], "lines": []}
                current["lines"].append(line)
    if current is not None:
        blocks.append(current)
    return blocks


def split_by_size(lines, max_size, overlap_lines):
    """Group lines into pieces of at most max_size characters."""
    pieces = []
    current = []
    for line in lines:
        if current and len("\n".join(current + [line])) > max_size:
            pieces.append("\n".join(current))
            current = current[-overlap_lines:]  # overlap: repeat the last lines
        current.append(line)
    if current:
        pieces.append("\n".join(current))
    return pieces


def chunk_document(sections, max_size=config.MAX_CHUNK_SIZE, overlap_lines=config.OVERLAP_LINES):
    """Return [{"text", "title", "page"}, ...] for any document."""
    chunks = []
    for block in split_by_titles(sections):
        if not block["lines"]:  # a title alone (e.g. a chapter): skip it
            continue
        for piece in split_by_size(block["lines"], max_size, overlap_lines):
            header = block["title"]
            if block["section"] and block["section"] != block["title"]:
                header = f"{block['section']} – {block['title']}"
            text = f"{header}\n{piece}" if header else piece            
            chunks.append({"text": text, "title": block["title"], "page": block["page"]})
    return chunks


if __name__ == "__main__":
    import sys
    from rag.loaders import load_file

    chunks = chunk_document(load_file(sys.argv[1]))
    print("Chunks :", len(chunks))
    for c in chunks[:3]:
        print(f"\n--- titre : {c['title'] or '(aucun)'} | page {c['page']} | {len(c['text'])} caractères")
        print(c["text"][:200])