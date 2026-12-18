import sys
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
    print("Pages with text:", len(pages))
    page_number, text = pages[19]
    print(f"Page {page_number}:\n{clean_text(text)[:800]}")

## controler si le script est exécuté directement et gérer les arguments de ligne de commande

if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        print("Usage: python script.py <path_to_pdf>", file=sys.stderr)
        sys.exit(1)