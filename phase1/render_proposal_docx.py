"""Render the Phase-I proposal Markdown to an editable DOCX file.

The converter is dependency-free: it writes the Office Open XML package with
the standard library only.  It supports the Markdown subset used by the
proposal (headings, paragraphs, bold/italic/code spans, fenced code, tables,
bullet and numbered lists, and block quotes).

Usage:
    python3 phase1/render_proposal_docx.py
"""

from __future__ import annotations

import html
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "qic2026_phase1_proposal.md"
TARGET = ROOT / "qic2026_phase1_proposal.docx"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

BODY_WIDTH = 10206  # A4 width minus 2 x 15 mm margins, in twips
FONT = "Georgia"
CODE_FONT = "Consolas"
BODY_HALF_POINTS = 19  # 9.5 pt
CODE_HALF_POINTS = 17  # 8.5 pt
TABLE_HALF_POINTS = 17

INLINE_RE = re.compile(
    r"(\*\*.+?\*\*|`[^`]+`|(?<!\*)\*[^*\n]+\*(?!\*))"
)


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def _runs(text: str) -> str:
    """Convert inline Markdown to WordprocessingML runs."""
    parts = INLINE_RE.split(text)
    out: List[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            content, rpr = part[2:-2], "<w:rPr><w:b/></w:rPr>"
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            content = part[1:-1]
            rpr = (
                "<w:rPr>"
                f'<w:rFonts w:ascii="{CODE_FONT}" w:hAnsi="{CODE_FONT}"/>'
                f'<w:sz w:val="{CODE_HALF_POINTS}"/>'
                '<w:shd w:val="clear" w:color="auto" w:fill="EEF3F6"/>'
                "</w:rPr>"
            )
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            content, rpr = part[1:-1], "<w:rPr><w:i/></w:rPr>"
        else:
            content, rpr = part, ""
        out.append(
            f'<w:r>{rpr}<w:t xml:space="preserve">{esc(content)}</w:t></w:r>'
        )
    return "".join(out)


def para(text: str = "", style: str | None = None, ppr_extra: str = "") -> str:
    ppr = ""
    if style or ppr_extra:
        ppr = "<w:pPr>"
        if style:
            ppr += f'<w:pStyle w:val="{style}"/>'
        ppr += ppr_extra
        ppr += "</w:pPr>"
    return f"<w:p>{ppr}{_runs(text)}</w:p>"


def code_block(lines: Sequence[str]) -> str:
    if not lines:
        lines = [""]
    content = []
    for index, line in enumerate(lines):
        if index:
            content.append("<w:br/>")
        content.append(f'<w:t xml:space="preserve">{esc(line)}</w:t>')
    return (
        "<w:p>"
        '<w:pPr><w:pStyle w:val="Code"/>'
        '<w:shd w:val="clear" w:color="auto" w:fill="F2F5F7"/>'
        "</w:pPr>"
        f'<w:r><w:rPr><w:rFonts w:ascii="{CODE_FONT}" w:hAnsi="{CODE_FONT}"/>'
        f'<w:sz w:val="{CODE_HALF_POINTS}"/></w:rPr>{"".join(content)}</w:r>'
        "</w:p>"
    )


def list_paragraph(text: str, number: str | None = None) -> str:
    """Render a bullet or a manually numbered list item.

    Manual numbers preserve the source order and restart per list, which Word's
    shared numbering definitions do not do without extra instances.
    """
    if number is None:
        ppr = (
            "<w:pPr>"
            '<w:pStyle w:val="ListParagraph"/>'
            '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>'
            "</w:pPr>"
        )
        content = _runs(text)
    else:
        ppr = (
            "<w:pPr>"
            '<w:pStyle w:val="ListParagraph"/>'
            '<w:ind w:left="360" w:hanging="180"/>'
            "</w:pPr>"
        )
        content = _runs(f"{number}. {text}")
    return f"<w:p>{ppr}{content}</w:p>"


def table(rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return ""
    header = rows[0]
    body = rows[2:] if len(rows) > 1 and _is_separator(rows[1]) else rows[1:]
    n_cols = max(1, len(header))
    col_width = BODY_WIDTH // n_cols
    borders = (
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="A6B8C2"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="A6B8C2"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="A6B8C2"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="A6B8C2"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="A6B8C2"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="A6B8C2"/>'
        "</w:tblBorders>"
    )
    out = [
        "<w:tbl>",
        "<w:tblPr>",
        '<w:tblW w:w="5000" w:type="pct"/>',
        '<w:tblLayout w:type="fixed"/>',
        borders,
        '<w:tblCellMar><w:left w:w="80" w:type="dxa"/>'
        '<w:right w:w="80" w:type="dxa"/></w:tblCellMar>',
        "</w:tblPr>",
        "<w:tblGrid>",
        *[f'<w:gridCol w:w="{col_width}"/>' for _ in range(n_cols)],
        "</w:tblGrid>",
    ]
    for r_index, row in enumerate([header, *body]):
        out.append("<w:tr>")
        for c_index in range(n_cols):
            cell = row[c_index] if c_index < len(row) else ""
            shading = (
                '<w:shd w:val="clear" w:color="auto" w:fill="E8F0F4"/>'
                if r_index == 0
                else ""
            )
            out.append("<w:tc><w:tcPr>")
            out.append(f'<w:tcW w:w="{col_width}" w:type="dxa"/>')
            out.append(shading)
            out.append("</w:tcPr>")
            grow = (
                '<w:rPr><w:b/></w:rPr>' if r_index == 0 else ""
            )
            out.append(
                f"<w:p><w:pPr><w:pStyle w:val=\"TableText\"/></w:pPr>"
                f"<w:r>{grow}<w:t xml:space=\"preserve\">{_inline_esc(cell)}</w:t></w:r></w:p>"
            )
            out.append("</w:tc>")
        out.append("</w:tr>")
    out.append("</w:tbl>")
    out.append(para(""))
    return "".join(out)


def _inline_esc(text: str) -> str:
    """Escape a table cell; inline formatting is kept simple for readability."""
    return esc(text.replace("**", "").replace("`", ""))


def _is_separator(row: Sequence[str]) -> bool:
    return bool(row) and all(re.fullmatch(r":?-{2,}:?", cell.strip()) for cell in row)


def _table_cells(line: str) -> List[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def parse_blocks(lines: Sequence[str]) -> List[str]:
    blocks: List[str] = []
    index = 0
    while index < len(lines):
        raw = lines[index]
        stripped = raw.strip()
        if not stripped:
            index += 1
            continue

        if stripped.startswith("```"):
            index += 1
            code: List[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code.append(lines[index].rstrip("\n"))
                index += 1
            index += 1
            blocks.append(code_block(code))
            continue

        if stripped.startswith("|"):
            rows: List[List[str]] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(_table_cells(lines[index]))
                index += 1
            blocks.append(table(rows))
            continue

        heading = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if heading:
            level = len(heading.group(1))
            style = {1: "Title", 2: "Heading1", 3: "Heading2", 4: "Heading3"}[level]
            blocks.append(para(heading.group(2), style=style))
            index += 1
            continue

        if re.match(r"^[-*]\s+", stripped):
            while index < len(lines) and re.match(r"^[-*]\s+", lines[index].strip()):
                item = re.sub(r"^[-*]\s+", "", lines[index].strip())
                blocks.append(list_paragraph(item))
                index += 1
            continue

        if re.match(r"^\d+\.\s+", stripped):
            while index < len(lines) and re.match(r"^\d+\.\s+", lines[index].strip()):
                match = re.match(r"^(\d+)\.\s+(.*)$", lines[index].strip())
                assert match is not None
                blocks.append(list_paragraph(match.group(2), number=match.group(1)))
                index += 1
            continue

        if stripped.startswith(">"):
            quote: List[str] = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote.append(lines[index].strip().lstrip(">").strip())
                index += 1
            blocks.append(para(" ".join(quote), style="Quote"))
            continue

        if stripped in ("---", "***"):
            blocks.append(para("", style="Spacer"))
            index += 1
            continue

        paragraph: List[str] = []
        while index < len(lines):
            candidate = lines[index].strip()
            if (
                not candidate
                or candidate.startswith("```")
                or candidate.startswith("|")
                or candidate.startswith(">")
                or re.match(r"^#{1,4}\s+", candidate)
                or re.match(r"^[-*]\s+", candidate)
                or re.match(r"^\d+\.\s+", candidate)
                or candidate in ("---", "***")
            ):
                break
            paragraph.append(candidate)
            index += 1
        blocks.append(para(" ".join(paragraph)))
    return blocks


STYLES = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="{W_NS}">
  <w:docDefaults>
    <w:rPrDefault><w:rPr>
      <w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:eastAsia="{FONT}" w:cs="{FONT}"/>
      <w:sz w:val="{BODY_HALF_POINTS}"/><w:szCs w:val="{BODY_HALF_POINTS}"/>
    </w:rPr></w:rPrDefault>
    <w:pPrDefault><w:pPr>
      <w:spacing w:after="70" w:line="248" w:lineRule="auto"/>
    </w:pPr></w:pPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/><w:qFormat/>
    <w:pPr><w:spacing w:after="70" w:line="248" w:lineRule="auto"/></w:pPr>
    <w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}"/><w:sz w:val="{BODY_HALF_POINTS}"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:qFormat/>
    <w:pPr><w:spacing w:before="0" w:after="180" w:line="240" w:lineRule="auto"/></w:pPr>
    <w:rPr><w:b/><w:color w:val="0B4F6C"/><w:sz w:val="36"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
    <w:pPr><w:keepNext/><w:spacing w:before="220" w:after="70"/><w:outlineLvl w:val="0"/></w:pPr>
    <w:rPr><w:b/><w:color w:val="0B4F6C"/><w:sz w:val="28"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
    <w:pPr><w:keepNext/><w:spacing w:before="150" w:after="50"/><w:outlineLvl w:val="1"/></w:pPr>
    <w:rPr><w:b/><w:color w:val="123B4A"/><w:sz w:val="22"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading3">
    <w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
    <w:pPr><w:keepNext/><w:spacing w:before="120" w:after="40"/><w:outlineLvl w:val="2"/></w:pPr>
    <w:rPr><w:b/><w:color w:val="123B4A"/><w:sz w:val="20"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Code">
    <w:name w:val="Code"/><w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="60" w:after="60" w:line="230" w:lineRule="auto"/>
      <w:ind w:left="120"/><w:shd w:val="clear" w:color="auto" w:fill="F2F5F7"/></w:pPr>
    <w:rPr><w:rFonts w:ascii="{CODE_FONT}" w:hAnsi="{CODE_FONT}"/><w:sz w:val="{CODE_HALF_POINTS}"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="TableText">
    <w:name w:val="Table Text"/><w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:after="20" w:line="230" w:lineRule="auto"/></w:pPr>
    <w:rPr><w:sz w:val="{TABLE_HALF_POINTS}"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="ListParagraph">
    <w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:after="40"/><w:ind w:left="360"/></w:pPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Quote">
    <w:name w:val="Quote"/><w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:after="70"/><w:ind w:left="300"/></w:pPr>
    <w:rPr><w:i/><w:color w:val="34495E"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Spacer">
    <w:name w:val="Spacer"/><w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:after="0" w:line="80" w:lineRule="auto"/></w:pPr>
  </w:style>
</w:styles>
"""

NUMBERING = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:numbering xmlns:w="{W_NS}">
  <w:abstractNum w:abstractNumId="0">
    <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/>
      <w:lvlText w:val="\u2022"/><w:lvlJc w:val="left"/>
      <w:pPr><w:ind w:left="360" w:hanging="180"/></w:pPr>
      <w:rPr><w:rFonts w:ascii="Symbol" w:hAnsi="Symbol"/></w:rPr></w:lvl>
  </w:abstractNum>
  <w:abstractNum w:abstractNumId="1">
    <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/>
      <w:lvlText w:val="%1."/><w:lvlJc w:val="left"/>
      <w:pPr><w:ind w:left="360" w:hanging="180"/></w:pPr></w:lvl>
  </w:abstractNum>
  <w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>
  <w:num w:numId="2"><w:abstractNumId w:val="1"/></w:num>
</w:numbering>
"""


def document(body: str) -> str:
    sect = (
        "<w:sectPr>"
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="850" w:right="850" w:bottom="850" w:left="850" '
        'w:header="425" w:footer="425" w:gutter="0"/>'
        "</w:sectPr>"
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{W_NS}" xmlns:r="{R_NS}">'
        f"<w:body>{body}{sect}</w:body></w:document>"
    )


def content_types() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>
"""


def root_rels() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>
"""


def document_rels() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>
</Relationships>
"""


def core_props() -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/"
 xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>QIC-2026 Phase I — Clinical Gene Panel Design</dc:title>
  <dc:creator>QIC-2026 Clinical Gene Panel Design team</dc:creator>
  <cp:lastModifiedBy>QIC-2026 team</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>
</cp:coreProperties>
"""


APP_PROPS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
 xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Python OOXML writer</Application>
</Properties>
"""


def render(source: Path = SOURCE, target: Path = TARGET) -> Path:
    lines = source.read_text(encoding="utf-8").splitlines()
    body = "".join(parse_blocks(lines))
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types())
        archive.writestr("_rels/.rels", root_rels())
        archive.writestr("word/document.xml", document(body))
        archive.writestr("word/styles.xml", STYLES)
        archive.writestr("word/numbering.xml", NUMBERING)
        archive.writestr("word/_rels/document.xml.rels", document_rels())
        archive.writestr("docProps/core.xml", core_props())
        archive.writestr("docProps/app.xml", APP_PROPS)
    return target


if __name__ == "__main__":
    path = render()
    print(f"wrote {path}")
