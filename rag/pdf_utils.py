import sys
import json
import pymupdf


## extraire les pages non vides d'un PDF et nettoyer le texte

def extract_pages(pdf_path):
    """Return [(page_number, text), ...] for non-empty pages."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            text = page.get_text()
            if text.strip():  
                pages.append((page_number, text))
    return pages

## Nettoyer le texte en supprimant les lignes vides et les lignes de numéros de page ("-", "20").

def clean_text(text):
    """Remove empty lines and page-number lines ("-", "20")."""
    clean_lines = []
    for line in text.splitlines():
        line = line.strip()
        if line == "":
            continue
        if line == "-" or line.isdigit():
            continue
        clean_lines.append(line)
    return "\n".join(clean_lines)

## la fonction principale pour extraire et nettoyer le texte d'un PDF
def main(pdf_path):
    pages = extract_pages(pdf_path)
    articles = split_articles(pages)
    print("Number of articles:", len(articles))
    print(articles[20])
    save_articles(articles, "data/articles.json")
    print("Saved to data/articles.json")

def save_articles(articles, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)
        pass

def split_articles(pages):
    """Split the cleaned text into articles: [{"article", "page", "text"}, ...]."""
    articles = []
    current = None
    for page_number, text in pages:
        for line in clean_text(text).splitlines():
            if is_article_title(line):
                if current is not None:
                    articles.append(current)
                number = line.replace("Article", "").strip()
                current = {"article": number, "page": page_number, "text": ""}
            elif current is not None:
                current["text"] += line + " "
    if current is not None:
        articles.append(current)
    return articles


def is_article_title(line):
    """True for lines like 'Article 21', 'Article 16 bis', 'Article premier'."""
    words = line.split()
    return len(words) in (2, 3) and words[0] == "Article"



## controler si le script est exécuté directement et gérer les arguments de ligne de commande

if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        print("Usage: python script.py <path_to_pdf>", file=sys.stderr)
        sys.exit(1)


