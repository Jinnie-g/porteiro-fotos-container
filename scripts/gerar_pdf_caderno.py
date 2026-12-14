"""Gera o PDF do caderno de estudo a partir do Markdown.

Uso:  python scripts/gerar_pdf_caderno.py [docs/estudo/caderno_fase1_etl.md]
Requer: pip install markdown playwright  (e `playwright install chromium` fora do Colab/contêiner)
"""

import os
import re
import sys
from pathlib import Path

import markdown

RAIZ = Path(__file__).resolve().parents[1]

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10pt; line-height: 1.45; color: #1d1d1f; }
h1 { font-size: 16pt; color: #0b3d61; border-bottom: 2px solid #0b3d61; padding-bottom: 3px;
     margin-top: 22px; page-break-after: avoid; }
h2 { font-size: 12.5pt; color: #0b3d61; margin-top: 16px; page-break-after: avoid; }
h1 + *, h2 + * { page-break-before: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 8.8pt; page-break-inside: auto; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #c9d3dd; padding: 3px 6px; vertical-align: top; text-align: left; }
th { background: #e8f0f7; }
blockquote { background: #fff7e0; border-left: 4px solid #f0a500; margin: 10px 0; padding: 6px 10px;
             page-break-inside: avoid; }
blockquote p { margin: 2px 0; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.6pt; background: #f2f4f7; padding: 0 2px; }
hr { border: 0; border-top: 1px solid #d0d7de; margin: 14px 0; }
.capa { text-align: center; padding-top: 70mm; page-break-after: always; }
.capa h1 { border: 0; font-size: 22pt; }
.capa .sub { font-size: 12pt; color: #555; }
a { color: #0b5394; word-break: break-all; }
"""


def frontmatter(texto: str) -> tuple[dict, str]:
    m = re.match(r"^---\n(.*?)\n---\n", texto, re.S)
    if not m:
        return {}, texto
    meta = dict(re.findall(r'^(\w+):\s*"?(.*?)"?\s*$', m.group(1), re.M))
    return meta, texto[m.end():]


def main(md_path: Path) -> Path:
    meta, corpo = frontmatter(md_path.read_text(encoding="utf-8"))
    html_corpo = markdown.markdown(corpo, extensions=["tables", "fenced_code", "sane_lists"])
    capa = (f'<div class="capa"><h1>{meta.get("title", md_path.stem)}</h1>'
            f'<p class="sub">{meta.get("subtitle", "")}</p><p class="sub">{meta.get("date", "")}</p></div>')
    html = (f'<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8"><style>{CSS}</style>'
            f'</head><body>{capa}{html_corpo}</body></html>')
    saida = md_path.with_suffix(".pdf")
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        exe = os.environ.get("CHROMIUM_PATH")  # opcional: navegador já instalado
        nav = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        pag = nav.new_page()
        pag.set_content(html, wait_until="load")
        pag.pdf(path=str(saida), format="A4", print_background=True, display_header_footer=True,
                header_template="<span></span>",
                footer_template='<div style="font-size:8px;width:100%;text-align:center;color:#777">'
                                'IC Porteiro de Fotos · <span class="pageNumber"></span>/'
                                '<span class="totalPages"></span></div>',
                margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"})
        nav.close()
    print(saida)
    return saida


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "docs/estudo/caderno_fase1_etl.md")
