"""Render the Phase-I proposal Markdown to a print-ready HTML file.

No third-party dependency is required.  Open the generated HTML in a browser
and use "Print → Save as PDF" with A4 paper to produce the submission PDF.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "qic2026_phase1_proposal.md"
TARGET = ROOT / "qic2026_phase1_proposal.html"

CSS = """
@page { size: A4; margin: 15mm 15mm 15mm 15mm; }
* { box-sizing: border-box; }
body {
  font-family: "DejaVu Serif", Georgia, "Times New Roman", serif;
  font-size: 9.8pt;
  line-height: 1.34;
  color: #17202a;
  max-width: 180mm;
  margin: 0 auto;
}
h1 { font-size: 17pt; line-height: 1.12; margin: 0 0 3mm; color: #0b4f6c; }
h2 { font-size: 12.5pt; margin: 4.5mm 0 1.5mm; color: #0b4f6c; border-bottom: 1px solid #c9d6df; padding-bottom: 0.8mm; }
h3 { font-size: 10.6pt; margin: 3mm 0 1.2mm; color: #123b4a; }
p { margin: 0 0 2.4mm; text-align: justify; }
ul, ol { margin: 0 0 2.4mm 5mm; padding: 0; }
li { margin: 0 0 1mm; }
code { font-family: "DejaVu Sans Mono", Consolas, monospace; font-size: 8.6pt; background: #eef3f6; padding: 0.2mm 1mm; border-radius: 1mm; }
pre { background: #f4f7f9; border-left: 2.5pt solid #0b4f6c; padding: 2.5mm 3mm; overflow-x: auto; margin: 0 0 3mm; }
pre code { background: transparent; padding: 0; font-size: 8.4pt; line-height: 1.35; }
table { border-collapse: collapse; width: 100%; margin: 1mm 0 3mm; font-size: 8.8pt; }
th, td { border: 0.5pt solid #b8c7d0; padding: 1.1mm 1.6mm; text-align: left; vertical-align: top; }
th { background: #e8f0f4; font-weight: bold; }
strong { color: #102b36; }
blockquote { margin: 0 0 2.4mm; padding-left: 3mm; border-left: 2pt solid #7aa6b8; color: #34495e; }
"""


def _inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    return text


def _table(lines: list[str]) -> str:
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows.append(cells)
    if len(rows) < 2:
        return ""
    header = rows[0]
    body = rows[2:] if all(set(cell) <= {"-", ":", " "} for cell in rows[1]) else rows[1:]
    out = ["<table>", "<thead><tr>"]
    out.extend(f"<th>{_inline(cell)}</th>" for cell in header)
    out.append("</tr></thead><tbody>")
    for row in body:
        out.append("<tr>")
        out.extend(f"<td>{_inline(cell)}</td>" for cell in row)
        out.append("</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def markdown_to_html(source: str) -> str:
    lines = source.splitlines()
    out: list[str] = []
    index = 0
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            out.append(f"<p>{_inline(' '.join(paragraph))}</p>")
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            index += 1
            continue
        if stripped.startswith("```"):
            flush_paragraph()
            index += 1
            code_lines = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(html.escape(lines[index]))
                index += 1
            index += 1
            out.append("<pre><code>" + "\n".join(code_lines) + "</code></pre>")
            continue
        if stripped.startswith("|"):
            flush_paragraph()
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            out.append(_table(table_lines))
            continue
        heading = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            out.append(f"<h{level}>{_inline(heading.group(2))}</h{level}>")
            index += 1
            continue
        if re.match(r"^[-*]\s+", stripped):
            flush_paragraph()
            items = []
            while index < len(lines) and re.match(r"^[-*]\s+", lines[index].strip()):
                items.append(re.sub(r"^[-*]\s+", "", lines[index].strip()))
                index += 1
            out.append("<ul>" + "".join(f"<li>{_inline(item)}</li>" for item in items) + "</ul>")
            continue
        if re.match(r"^\d+\.\s+", stripped):
            flush_paragraph()
            items = []
            while index < len(lines) and re.match(r"^\d+\.\s+", lines[index].strip()):
                items.append(re.sub(r"^\d+\.\s+", "", lines[index].strip()))
                index += 1
            out.append("<ol>" + "".join(f"<li>{_inline(item)}</li>" for item in items) + "</ol>")
            continue
        if stripped.startswith(">"):
            flush_paragraph()
            quote = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote.append(lines[index].strip().lstrip(">").strip())
                index += 1
            out.append(f"<blockquote>{_inline(' '.join(quote))}</blockquote>")
            continue
        paragraph.append(stripped)
        index += 1
    flush_paragraph()
    return "\n".join(out)


def render(source: Path = SOURCE, target: Path = TARGET) -> Path:
    body = markdown_to_html(source.read_text(encoding="utf-8"))
    document = (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<title>QIC-2026 Phase I proposal</title>\n"
        f"<style>{CSS}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n"
    )
    target.write_text(document, encoding="utf-8")
    return target


if __name__ == "__main__":
    path = render()
    print(f"wrote {path}")
