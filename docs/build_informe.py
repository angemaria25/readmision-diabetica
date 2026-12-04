"""Convierte ``informe.md`` en ``informe.html`` (listo para imprimir a PDF).

El conversor es deliberadamente pequeño y sin dependencias: interpreta los
elementos de Markdown que usa el informe (títulos, párrafos, negritas, cursivas,
código en línea, listas, tablas, reglas y la directiva ``{{FIG:...}}``) y luego
inserta los SVG de las figuras en línea.

Uso:

    python docs/build_informe.py
    # genera docs/informe.html y, si encuentra Microsoft Edge o Chrome,
    # también docs/informe.pdf (impresión sin interfaz)
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "informe.md"
OUT = HERE / "informe.html"
PDF = HERE / "informe.pdf"
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge", "google-chrome", "chromium", "chrome",
]
SENTINEL = "\x00STAR\x00"

CSS = """
@page { size: A4; margin: 16mm 15mm 15mm 15mm; }
* { box-sizing: border-box; }
body {
  font-family: "Georgia", "Times New Roman", serif;
  font-size: 10.2pt; line-height: 1.42; color: #1a1a1a; margin: 0;
  text-align: justify; hyphens: auto;
}
h1 { font-size: 18pt; margin: 0 0 2pt 0; text-align: left; }
h3 { font-size: 11.5pt; font-weight: normal; font-style: italic; color: #444;
     margin: 0 0 10pt 0; text-align: left; }
h2 { font-size: 12.5pt; margin: 14pt 0 4pt 0; border-bottom: 1px solid #bbb;
     padding-bottom: 2pt; page-break-after: avoid; }
p { margin: 0 0 6pt 0; }
ul, ol { margin: 0 0 6pt 0; padding-left: 16pt; }
li > ul, li > ol { margin: 2pt 0 0 0; }
li { margin-bottom: 2pt; }
code { font-family: "Consolas", monospace; font-size: 9pt; background: #f2f2f2;
       padding: 0 2px; border-radius: 2px; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 8pt 0;
        font-size: 9.2pt; page-break-inside: avoid; }
th, td { border: 1px solid #c8c8c8; padding: 2.5pt 5pt; }
th { background: #eef2f7; text-align: left; }
td { text-align: left; }
tr:nth-child(even) td { background: #fafafa; }
figure { margin: 8pt 0; page-break-inside: avoid; text-align: center; }
figure svg { max-width: 100%; height: auto; }
.fila { display: flex; gap: 8pt; }
.fila figure { flex: 1; }
figcaption { font-size: 8.6pt; color: #555; margin-top: 3pt; text-align: left; }
hr { border: none; border-top: 1px solid #ccc; margin: 10pt 0; }
.appendix { page-break-before: always; }
"""


def read_source(path: Path) -> str:
    """Lee el Markdown tolerando BOM y codificaciones ANSI/Windows.

    Muchos editores de Windows guardan el archivo en UTF-8 con BOM o en ANSI
    (cp1252). Leído siempre como UTF-8 sin BOM, el BOM rompería el primer título
    y una codificación ANSI provocaría un ``UnicodeDecodeError``. Aquí se prueban
    varias codificaciones y se avisa por consola de cuál se usó.
    """

    data = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if encoding != "utf-8-sig":
            print(f"Aviso: {path.name} no está en UTF-8 sin BOM; se leyó como {encoding}.")
        return text.lstrip("\ufeff")
    return data.decode("utf-8", "replace").lstrip("\ufeff")


def inline(text: str) -> str:
    """Aplica el formato en línea (negrita, cursiva, código) a ``text``."""

    text = text.replace("\\*", SENTINEL)
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<em>\1</em>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    return text.replace(SENTINEL, "*")


def render_table(rows: list[str]) -> str:
    cells = [[c.strip() for c in row.strip().strip("|").split("|")] for row in rows]
    head, body = cells[0], [r for r in cells[2:]]
    out = ["<table>", "<thead><tr>"]
    out += [f"<th>{inline(c)}</th>" for c in head]
    out += ["</tr></thead>", "<tbody>"]
    for row in body:
        out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def render_list(block: list[str]) -> str:
    """Listas con anidamiento por sangría y viñetas que ocupan varias líneas."""
    items: list[tuple[int, bool, str]] = []  # (sangría, ordenada, texto)
    for line in block:
        m = re.match(r"^(\s*)(- |\d+\.\s)(.*)$", line)
        if m:
            items.append((len(m.group(1)), m.group(2) != "- ", m.group(3).strip()))
        elif items:
            ind, ordered, text = items[-1]
            items[-1] = (ind, ordered, text + " " + line.strip())

    def build(pos: int, indent: int) -> tuple[str, int]:
        tag = "ol" if items[pos][1] else "ul"
        html_out = [f"<{tag}>"]
        while pos < len(items) and items[pos][0] >= indent:
            ind, _, text = items[pos]
            if ind > indent:
                sub, pos = build(pos, ind)
                html_out[-1] = html_out[-1].removesuffix("</li>") + sub + "</li>"
                continue
            html_out.append(f"<li>{inline(text)}</li>")
            pos += 1
        html_out.append(f"</{tag}>")
        return "".join(html_out), pos

    result, _ = build(0, items[0][0])
    return result


def render_figure(spec: str) -> str:
    rel, caption = spec.split("|", 1)
    svg_path = HERE / rel.strip()
    if not svg_path.exists():
        raise SystemExit(
            f"No se encontró la figura '{svg_path}'.\n"
            "Genera antes los resultados y las figuras:\n"
            "  python -m readmision.cli all"
        )
    svg = svg_path.read_text(encoding="utf-8")
    return f'<figure>{svg}<figcaption>{inline(caption.strip())}</figcaption></figure>'


def convert(markdown: str) -> str:
    lines = markdown.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("{{FIG:"):
            out.append(render_figure(stripped[len("{{FIG:"):-2]))
            i += 1
            continue

        if stripped.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            out.append(render_table(block))
            continue

        if stripped.startswith("### "):
            out.append(f"<h3>{inline(stripped[4:])}</h3>")
            i += 1
            continue
        if stripped.startswith("## "):
            title = stripped[3:]
            cls = ' class="appendix"' if title.startswith("Apéndice") else ""
            out.append(f"<h2{cls}>{inline(title)}</h2>")
            i += 1
            continue
        if stripped.startswith("# "):
            out.append(f"<h1>{inline(stripped[2:])}</h1>")
            i += 1
            continue

        if stripped == "---":
            out.append("<hr>")
            i += 1
            continue

        if stripped.startswith("- ") or re.match(r"^\d+\.\s", stripped):
            block = []
            while i < len(lines) and lines[i].strip():
                nxt = lines[i]
                is_item = re.match(r"^\s*(- |\d+\.\s)", nxt)
                if not is_item and not nxt.startswith(" "):
                    break
                block.append(nxt)
                i += 1
            out.append(render_list(block))
            continue

        # Párrafo: se acumulan líneas hasta una línea vacía o un bloque nuevo.
        para = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if not nxt or nxt.startswith(("|", "#", "{{FIG:", "- ")) or re.match(r"^\d+\.\s", nxt):
                break
            para.append(nxt)
            i += 1
        out.append(f"<p>{inline(' '.join(para))}</p>")

    body = "\n".join(out)
    return (
        "<!DOCTYPE html>\n<html lang=\"es\"><head><meta charset=\"utf-8\">"
        f"<title>Informe Proyecto 2 — Reingreso hospitalario en pacientes diabéticos</title><style>{CSS}</style></head>"
        f"<body>{body}</body></html>\n"
    )


def to_pdf() -> None:
    exe = next((b for b in BROWSERS if Path(b).exists() or shutil.which(b)), None)
    if exe is None:
        print("No se encontró Edge/Chrome: abrir informe.html e imprimir a PDF.")
        return
    before = PDF.stat().st_mtime if PDF.exists() else 0.0
    # Perfil temporal propio: evita que el navegador delegue en una ventana ya
    # abierta y termine sin escribir el PDF.
    profile = tempfile.mkdtemp(prefix="informe_pdf_")
    subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={profile}", f"--print-to-pdf={PDF}", OUT.as_uri()],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # En Windows el lanzador puede terminar antes de que el PDF esté escrito.
    for _ in range(60):
        if PDF.exists() and PDF.stat().st_mtime > before:
            time.sleep(1)  # margen para que termine de escribirse
            break
        time.sleep(0.5)
    shutil.rmtree(profile, ignore_errors=True)
    if not PDF.exists() or PDF.stat().st_mtime <= before:
        print("Aviso: el PDF no se actualizó (¿está abierto en otro programa?).")
        return
    print("Generado:", PDF)


def main() -> None:
    OUT.write_text(convert(read_source(SRC)), encoding="utf-8")
    print("Generado:", OUT)
    to_pdf()


if __name__ == "__main__":
    main()
