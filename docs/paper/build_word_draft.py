from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_ROW_HEIGHT_RULE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "docs" / "paper" / "roadsceneagent_zh_draft.md"
DEFAULT_OUTPUT = ROOT / "docs" / "paper" / "roadsceneagent_zh_draft.docx"

CN_BODY = "SimSun"
CN_HEADING = "SimHei"
WESTERN = "Times New Roman"
MATH_FONT = "Cambria Math"

PAGE_WIDTH = Cm(21.0)
PAGE_HEIGHT = Cm(29.7)
MARGIN_LEFT = Cm(2.65)
MARGIN_RIGHT = Cm(2.35)
MARGIN_TOP = Cm(2.35)
MARGIN_BOTTOM = Cm(2.20)
CONTENT_WIDTH = Cm(16.0)


def set_run_font(run, *, east_asia: str = CN_BODY, latin: str = WESTERN, size: float = 10.5,
                 bold: bool | None = None, italic: bool | None = None, color: str | None = None) -> None:
    run.font.name = latin
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east_asia)


def set_style_font(style, *, east_asia: str, latin: str, size: float, bold: bool = False,
                   color: str = "111111") -> None:
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east_asia)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_width(cell, width_twips: int) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_twips))
    tc_w.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "1")
    tr_pr.append(tbl_header)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def set_table_width(table, width_twips: int) -> None:
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(width_twips))
    tbl_w.set(qn("w:type"), "dxa")


def set_keep_with_next(paragraph, value: bool = True) -> None:
    paragraph.paragraph_format.keep_with_next = value


def set_keep_lines(paragraph, value: bool = True) -> None:
    paragraph.paragraph_format.keep_together = value
    paragraph.paragraph_format.widow_control = True


def add_field(run, instruction: str) -> None:
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = instruction
    fld_char_sep = OxmlElement("w:fldChar")
    fld_char_sep.set(qn("w:fldCharType"), "separate")
    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char_begin, instr_text, fld_char_sep, fld_char_end])


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = PAGE_WIDTH
    section.page_height = PAGE_HEIGHT
    section.left_margin = MARGIN_LEFT
    section.right_margin = MARGIN_RIGHT
    section.top_margin = MARGIN_TOP
    section.bottom_margin = MARGIN_BOTTOM
    section.header_distance = Cm(1.10)
    section.footer_distance = Cm(1.05)

    styles = doc.styles
    normal = styles["Normal"]
    set_style_font(normal, east_asia=CN_BODY, latin=WESTERN, size=10.5)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.first_line_indent = Pt(21)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    normal.paragraph_format.line_spacing = Pt(18.5)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.widow_control = True

    title = styles["Title"]
    set_style_font(title, east_asia=CN_HEADING, latin=WESTERN, size=18, bold=True)
    title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(4)
    title.paragraph_format.space_after = Pt(8)
    title.paragraph_format.keep_with_next = True

    subtitle = styles.add_style("Paper Subtitle", WD_STYLE_TYPE.PARAGRAPH)
    set_style_font(subtitle, east_asia=CN_BODY, latin=WESTERN, size=10.5, color="4B5563")
    subtitle.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(8)
    subtitle.paragraph_format.keep_with_next = True

    toc_title = styles.add_style("Paper TOC Title", WD_STYLE_TYPE.PARAGRAPH)
    set_style_font(toc_title, east_asia=CN_HEADING, latin=WESTERN, size=15.0, bold=True)
    toc_title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    toc_title.paragraph_format.first_line_indent = Pt(0)
    toc_title.paragraph_format.space_before = Pt(6)
    toc_title.paragraph_format.space_after = Pt(10)
    toc_title.paragraph_format.keep_with_next = True

    for name, size, before, after in [
        ("Heading 1", 15.0, 14, 7),
        ("Heading 2", 12.5, 10, 5),
        ("Heading 3", 11.0, 8, 3),
    ]:
        style = styles[name]
        set_style_font(style, east_asia=CN_HEADING, latin=WESTERN, size=size, bold=True)
        style.paragraph_format.left_indent = Pt(0)
        style.paragraph_format.first_line_indent = Pt(0)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.keep_together = True

    caption = styles["Caption"]
    set_style_font(caption, east_asia=CN_BODY, latin=WESTERN, size=9.0, color="333333")
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.first_line_indent = Pt(0)
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(6)
    caption.paragraph_format.keep_together = True

    quote = styles["Quote"]
    set_style_font(quote, east_asia=CN_BODY, latin=WESTERN, size=9.0, color="555555")
    quote.paragraph_format.left_indent = Cm(0.7)
    quote.paragraph_format.right_indent = Cm(0.7)
    quote.paragraph_format.first_line_indent = Pt(0)
    quote.paragraph_format.space_before = Pt(4)
    quote.paragraph_format.space_after = Pt(7)

    for name in ["List Bullet", "List Number"]:
        style = styles[name]
        set_style_font(style, east_asia=CN_BODY, latin=WESTERN, size=10.5)
        style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        style.paragraph_format.line_spacing = Pt(18.5)
        style.paragraph_format.space_after = Pt(0)

    equation = styles.add_style("Paper Equation", WD_STYLE_TYPE.PARAGRAPH)
    set_style_font(equation, east_asia=MATH_FONT, latin=MATH_FONT, size=10.5)
    equation.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    equation.paragraph_format.first_line_indent = Pt(0)
    equation.paragraph_format.space_before = Pt(5)
    equation.paragraph_format.space_after = Pt(5)
    equation.paragraph_format.keep_together = True

    reference = styles.add_style("Paper Reference", WD_STYLE_TYPE.PARAGRAPH)
    set_style_font(reference, east_asia=CN_BODY, latin=WESTERN, size=9.5)
    reference.paragraph_format.left_indent = Pt(21)
    reference.paragraph_format.first_line_indent = Pt(-21)
    reference.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    reference.paragraph_format.line_spacing = Pt(16.5)
    reference.paragraph_format.space_after = Pt(3)

    table_text = styles.add_style("Paper Table Text", WD_STYLE_TYPE.PARAGRAPH)
    set_style_font(table_text, east_asia=CN_BODY, latin=WESTERN, size=8.5)
    table_text.paragraph_format.first_line_indent = Pt(0)
    table_text.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    table_text.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    table_text.paragraph_format.line_spacing = Pt(13.5)
    table_text.paragraph_format.space_after = Pt(0)

    code_style = styles.add_style("Inline Code", WD_STYLE_TYPE.CHARACTER)
    code_style.font.name = "Consolas"
    code_style.font.size = Pt(9.0)
    code_style.font.color.rgb = RGBColor(55, 65, 81)

    settings = doc.settings._element
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    settings.append(update_fields)

    core = doc.core_properties
    core.title = "RoadSceneAgent：基于交互图与可复用场景片段的自动驾驶轨迹级场景生成框架"
    core.subject = "中文期刊论文初稿"
    core.keywords = "自动驾驶测试；场景生成；大语言模型；交互图；运动原语；轨迹验证"
    core.comments = "Generated from docs/paper/roadsceneagent_zh_draft.md"


def configure_header_footer(doc: Document) -> None:
    for section in doc.sections:
        header_p = section.header.paragraphs[0]
        header_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        header_p.paragraph_format.space_after = Pt(0)
        run = header_p.add_run("RoadSceneAgent 中文论文初稿")
        set_run_font(run, east_asia=CN_BODY, latin=WESTERN, size=8.5, color="777777")
        bottom = OxmlElement("w:pBdr")
        border = OxmlElement("w:bottom")
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "4")
        border.set(qn("w:space"), "3")
        border.set(qn("w:color"), "D1D5DB")
        bottom.append(border)
        header_p._p.get_or_add_pPr().append(bottom)

        footer_p = section.footer.paragraphs[0]
        footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer_p.paragraph_format.space_after = Pt(0)
        run = footer_p.add_run()
        set_run_font(run, size=9.0, color="666666")
        add_field(run, "PAGE")


INLINE_RE = re.compile(r"(\*\*.+?\*\*|`.+?`|\$[^$]+?\$|\*[^*]+?\*)")


def add_inline_text(paragraph, text: str, *, default_size: float = 10.5,
                    default_bold: bool = False) -> None:
    cursor = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > cursor:
            run = paragraph.add_run(text[cursor:match.start()])
            set_run_font(run, size=default_size, bold=default_bold)
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_run_font(run, size=default_size, bold=True)
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.style = "Inline Code"
        elif token.startswith("$"):
            run = paragraph.add_run(normalize_inline_math(token[1:-1]))
            set_run_font(run, east_asia=MATH_FONT, latin=MATH_FONT, size=default_size, italic=True)
        else:
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, size=default_size, italic=True)
        cursor = match.end()
    if cursor < len(text):
        run = paragraph.add_run(text[cursor:])
        set_run_font(run, size=default_size, bold=default_bold)


def normalize_inline_math(text: str) -> str:
    replacements = [
        (r"\mathcal{D}_M", "𝒟_M"),
        (r"\mathcal{D}_S", "𝒟_S"),
        (r"\Delta", "Δ"),
        (r"\kappa", "κ"),
        (r"\lambda", "λ"),
        (r"\chi", "χ"),
        (r"\tau", "τ"),
        (r"\phi", "φ"),
        (r"\psi", "ψ"),
        (r"\pi", "π"),
        (r"\dot r", "ṙ"),
        (r"^\circ", "°"),
        (r"\|", "‖"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    text = re.sub(r"_\{([^{}]+)\}", r"_\1", text)
    text = re.sub(r"\^\{([^{}]+)\}", r"^\1", text)
    return text.replace("τau", "τ").replace("\\", "")


def normalize_equation(raw: str) -> str:
    text = " ".join(raw.replace("\t", r"\tau").split())
    exact = {
        "Z=(M,A,G,F,P),": "Z = (M, A, G, F, P),",
        "Y=(T,V),": "Y = (T, V),",
        r"Q \xrightarrow{\text{semantic planning}} Z \xrightarrow{\text{deterministic execution}} Y.":
            "Q  —semantic planning→  Z  —deterministic execution→  Y.",
        r"S_M=0.35S_{topo}+0.25S_{tag}+0.20S_{sem}+0.15S_{route}+0.05S_{quality},":
            "S_M = 0.35 S_topo + 0.25 S_tag + 0.20 S_sem + 0.15 S_route + 0.05 S_quality,",
        r"e_{ij}=(a_i,a_j,c,p,\tau,d,\chi),": "e_ij = (a_i, a_j, c, p, τ, d, χ),",
        r"q_k=(a_k,r_k,s_k,l_k,\phi_k),": "q_k = (a_k, r_k, s_k, l_k, φ_k),",
        r"p(s,l)=r(s)+l\,n(s).": "p(s, l) = r(s) + l n(s).",
        r"h(u)=10u^3-15u^4+6u^5,\qquad u=\frac{s-s_0}{s_1-s_0},":
            "h(u) = 10u³ - 15u⁴ + 6u⁵,    u = (s-s₀)/(s₁-s₀),",
        r"l(s)=l_0+[l_1(s)-l_0]h(u).": "l(s) = l₀ + [l₁(s)-l₀] h(u).",
        r"t_i=t_i^0+\frac{d_i}{v_i},": "t_i = t_i⁰ + d_i/v_i,",
        r"\Delta t=t_{risk}-t_{ref}.": "Δt = t_risk - t_ref.",
        r"w(s)=\frac{1-\cos(\pi\max(0,1-|s-s_I|/L))}{2},":
            "w(s) = [1 - cos(π max(0, 1 - |s-s_I|/L))]/2,",
        r"l'(s)=l(s)+w(s)\operatorname{clip}(l_{target}(s),-l_{max},l_{max}).":
            "l′(s) = l(s) + w(s) clip(l_target(s), -l_max, l_max).",
        r"a_{lat}=v^2|\kappa|.": "a_lat = v² |κ|.",
        r"d_{min}=\min_t\|p_i(t)-p_j(t)\|_2.": "d_min = min_t ‖p_i(t) - p_j(t)‖₂.",
        r"v_c=-\frac{r^T\dot r}{\|r\|_2},": "v_c = -(rᵀ ṙ)/‖r‖₂,",
    }
    if text in exact:
        return exact[text]
    text = normalize_inline_math(text)
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = text.replace(r"\operatorname{clip}", "clip").replace(r"\qquad", "    ")
    return text


def add_equation(doc: Document, raw: str) -> None:
    p = doc.add_paragraph(style="Paper Equation")
    run = p.add_run(normalize_equation(raw))
    set_run_font(run, east_asia=MATH_FONT, latin=MATH_FONT, size=10.5)


def parse_table(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    rows: list[list[str]] = []
    index = start
    while index < len(lines) and lines[index].strip().startswith("|"):
        cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
        if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            rows.append(cells)
        index += 1
    return rows, index


def column_ratios(rows: list[list[str]]) -> list[float]:
    count = max(len(row) for row in rows)
    raw: list[float] = []
    for col in range(count):
        values = [row[col] if col < len(row) else "" for row in rows]
        max_len = max((len(re.sub(r"[`*$]", "", value)) for value in values), default=1)
        raw.append(max(9.0, min(24.0, max_len ** 0.72)))
    total = sum(raw)
    return [value / total for value in raw]


def add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    cols = max(len(row) for row in rows)
    table = doc.add_table(rows=len(rows), cols=cols)
    table.style = "Table Grid"
    total_twips = int(CONTENT_WIDTH.inches * 1440)
    set_table_width(table, total_twips)
    ratios = column_ratios(rows)

    for row_index, values in enumerate(rows):
        row = table.rows[row_index]
        prevent_row_split(row)
        row.height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
        for col_index in range(cols):
            cell = row.cells[col_index]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            width = max(700, int(total_twips * ratios[col_index]))
            set_cell_width(cell, width)
            cell.width = Inches(width / 1440)
            cell.margin_top = Cm(0.08)
            cell.margin_bottom = Cm(0.08)
            cell.margin_left = Cm(0.10)
            cell.margin_right = Cm(0.10)
            value = values[col_index] if col_index < len(values) else ""
            p = cell.paragraphs[0]
            p.style = "Paper Table Text"
            if row_index == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                set_cell_shading(cell, "E5E7EB")
                add_inline_text(p, value, default_size=8.5, default_bold=True)
            else:
                add_inline_text(p, value, default_size=8.5)
    set_repeat_table_header(table.rows[0])
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_picture(doc: Document, image_path: Path, alt_text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    shape = run.add_picture(str(image_path), width=Cm(15.6))
    doc_pr = shape._inline.docPr
    doc_pr.set("descr", alt_text)
    doc_pr.set("title", alt_text)


def add_toc(doc: Document) -> None:
    doc.add_page_break()
    doc.add_paragraph("目录", style="Paper TOC Title")
    toc_p = doc.add_paragraph()
    toc_p.paragraph_format.first_line_indent = Pt(0)
    toc_p.paragraph_format.line_spacing = 1.15
    run = toc_p.add_run()
    set_run_font(run, size=10.0)
    add_field(run, r'TOC \o "1-3" \h \z \u')
    doc.add_page_break()


def add_title(doc: Document, title_text: str) -> None:
    p = doc.add_paragraph(style="Title")
    add_inline_text(p, title_text, default_size=18, default_bold=True)
    english = doc.add_paragraph(style="Paper Subtitle")
    english.add_run(
        "RoadSceneAgent: An InteractionGraph-driven Framework with Reusable Scene Fragments "
        "for Trajectory-level Autonomous Driving Scenario Generation"
    )
    for run in english.runs:
        set_run_font(run, east_asia=CN_BODY, latin=WESTERN, size=10.5, italic=True, color="4B5563")


def add_markdown_document(doc: Document, source_path: Path) -> None:
    lines = source_path.read_text(encoding="utf-8").splitlines()
    source_dir = source_path.parent
    i = 0
    in_equation = False
    equation_lines: list[str] = []
    toc_inserted = False
    references_mode = False

    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        if line == "$$":
            if in_equation:
                add_equation(doc, " ".join(equation_lines))
                equation_lines = []
                in_equation = False
            else:
                in_equation = True
            i += 1
            continue
        if in_equation:
            equation_lines.append(raw)
            i += 1
            continue
        if not line:
            i += 1
            continue

        if line.startswith("# "):
            add_title(doc, line[2:].strip())
            i += 1
            continue
        if line.startswith("### "):
            p = doc.add_paragraph(style="Heading 2")
            add_inline_text(p, line[4:].strip(), default_size=12.5, default_bold=True)
            i += 1
            continue
        if line.startswith("## "):
            heading = line[3:].strip()
            if heading == "参考文献":
                references_mode = True
                p = doc.add_paragraph(style="Heading 1")
                p.paragraph_format.page_break_before = True
            else:
                p = doc.add_paragraph(style="Heading 1")
            add_inline_text(p, heading, default_size=15, default_bold=True)
            i += 1
            continue
        if line.startswith("> "):
            p = doc.add_paragraph(style="Quote")
            add_inline_text(p, line[2:].strip(), default_size=9)
            i += 1
            continue
        if line.startswith("!["):
            match = re.search(r"\(([^)]+)\)", line)
            if match:
                image_path = (source_dir / match.group(1)).resolve()
                if not image_path.exists():
                    raise FileNotFoundError(f"Missing figure: {image_path}")
                alt_match = re.match(r"!\[([^]]*)\]", line)
                alt_text = alt_match.group(1).strip() if alt_match else image_path.stem
                add_picture(doc, image_path, alt_text)
            i += 1
            continue
        if line.startswith("*图") and line.endswith("*"):
            p = doc.add_paragraph(style="Caption")
            add_inline_text(p, line[1:-1], default_size=9)
            i += 1
            continue
        if line.startswith("**表") and line.endswith("**"):
            p = doc.add_paragraph(style="Caption")
            p.paragraph_format.keep_with_next = True
            add_inline_text(p, line[2:-2], default_size=9, default_bold=True)
            i += 1
            continue
        if line.startswith("|"):
            rows, i = parse_table(lines, i)
            add_table(doc, rows)
            continue
        if re.match(r"^\d+\.\s+", line) and not references_mode:
            text = re.sub(r"^\d+\.\s+", "", line)
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.keep_together = True
            add_inline_text(p, text)
            i += 1
            continue
        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.keep_together = True
            add_inline_text(p, line[2:].strip())
            i += 1
            continue
        if references_mode and re.match(r"^\[\d+\]", line):
            p = doc.add_paragraph(style="Paper Reference")
            add_inline_text(p, line, default_size=9.5)
            i += 1
            continue

        p = doc.add_paragraph()
        set_keep_lines(p)
        if re.search(r"(定义为|表示为|写为|近似为|合速度为|计算为)$", line):
            p.paragraph_format.keep_with_next = True
        add_inline_text(p, line)
        if line.startswith("**关键词：**") and not toc_inserted:
            p.paragraph_format.space_after = Pt(4)
            add_toc(doc)
            toc_inserted = True
        i += 1


def build(source: Path, output: Path) -> None:
    doc = Document()
    configure_document(doc)
    configure_header_footer(doc)
    add_markdown_document(doc, source)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the RoadSceneAgent Chinese paper DOCX.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve())
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
