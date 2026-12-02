"""
Shared fonts, paragraph styles and flowable helpers for the PDF reports
(the same look as the interim notes). Every helper appends to the module-level `story`.
"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak
from reportlab.platypus import Paragraph as _RLParagraph
from reportlab.platypus import SimpleDocTemplate, Spacer, Table, TableStyle, XPreformatted
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")

# ---------------------------------------------------------------- fonts / styles
FONTS = "C:/Windows/Fonts"
pdfmetrics.registerFont(TTFont("Body", f"{FONTS}/calibri.ttf"))
pdfmetrics.registerFont(TTFont("Body-B", f"{FONTS}/calibrib.ttf"))
pdfmetrics.registerFont(TTFont("Body-I", f"{FONTS}/calibrii.ttf"))
pdfmetrics.registerFont(TTFont("Body-BI", f"{FONTS}/calibriz.ttf"))
pdfmetrics.registerFont(TTFont("Mono", f"{FONTS}/consola.ttf"))
pdfmetrics.registerFont(TTFont("Mono-B", f"{FONTS}/consolab.ttf"))
pdfmetrics.registerFont(TTFont("Math", f"{FONTS}/cambriai.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily  # noqa: E402

registerFontFamily("Body", normal="Body", bold="Body-B", italic="Body-I", boldItalic="Body-BI")
registerFontFamily("Mono", normal="Mono", bold="Mono-B", italic="Mono", boldItalic="Mono-B")
pdfmetrics.registerFont(TTFont("Sym", f"{FONTS}/seguisym.ttf"))
SYMBOLS = "∈∝∪≫✓"   # glyphs Calibri does not have


class Paragraph(_RLParagraph):
    """reportlab Paragraph that draws the few math symbols missing from Calibri with Segoe UI Symbol."""

    def __init__(self, text, *args, **kwargs):
        for ch in SYMBOLS if isinstance(text, str) else "":
            text = text.replace(ch, f"<font face='Sym'>{ch}</font>")
        super().__init__(text, *args, **kwargs)

INK = colors.HexColor("#1b1b1b")
INK2 = colors.HexColor("#52514e")
ACCENT = colors.HexColor("#2a78d6")
ACCENT_DARK = colors.HexColor("#184f95")
SHADE = colors.HexColor("#f3f2ee")
NOTE_BG = colors.HexColor("#eaf2fc")
WARN_BG = colors.HexColor("#fdf0e9")
RULE = colors.HexColor("#c3c2b7")

S = {
    "title": ParagraphStyle("title", fontName="Body-B", fontSize=26, leading=31, textColor=INK, alignment=TA_CENTER),
    "subtitle": ParagraphStyle("subtitle", fontName="Body", fontSize=13, leading=18, textColor=INK2, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="Body-B", fontSize=18, leading=22, textColor=ACCENT_DARK, spaceBefore=6, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="Body-B", fontSize=13.5, leading=17, textColor=INK, spaceBefore=10, spaceAfter=4),
    "h3": ParagraphStyle("h3", fontName="Body-B", fontSize=11.5, leading=14, textColor=INK2, spaceBefore=6, spaceAfter=2),
    "body": ParagraphStyle("body", fontName="Body", fontSize=10.5, leading=14.2, textColor=INK, spaceAfter=5),
    "small": ParagraphStyle("small", fontName="Body", fontSize=9, leading=11.5, textColor=INK2, spaceAfter=4),
    "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=10.5, leading=14, textColor=INK, leftIndent=14,
                             bulletIndent=3, spaceAfter=2.5),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=9.3, leading=11.5, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Body-B", fontSize=9.3, leading=11.5, textColor=INK),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8.3, leading=10.4, textColor=INK),
    "eq": ParagraphStyle("eq", fontName="Body", fontSize=11, leading=16, textColor=INK, alignment=TA_CENTER,
                         spaceBefore=3, spaceAfter=6),
    "caption": ParagraphStyle("caption", fontName="Body-I", fontSize=9, leading=11.5, textColor=INK2,
                              alignment=TA_CENTER, spaceAfter=8),
    "toc1": ParagraphStyle("toc1", fontName="Body-B", fontSize=11, leading=15, leftIndent=0),
    "toc2": ParagraphStyle("toc2", fontName="Body", fontSize=10, leading=13, leftIndent=16),
}


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


# ---------------------------------------------------------------- building blocks
story = []


def h1(text):
    story.append(PageBreak())
    p = Paragraph(text, S["h1"])
    p._toc_level = 0
    story.append(p)


def h2(text):
    p = Paragraph(text, S["h2"])
    p._toc_level = 1
    story.append(p)


def h3(text):
    story.append(Paragraph(text, S["h3"]))


def para(text, style="body"):
    story.append(Paragraph(text, S[style]))


def bullets(items):
    for it in items:
        story.append(Paragraph(it, S["bullet"], bulletText="•"))


def eq(text):
    story.append(Paragraph(text, S["eq"]))


def code(text):
    t = Table([[XPreformatted(text.strip("\n"), S["code"])]], colWidths=[17 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SHADE), ("BOX", (0, 0), (-1, -1), 0.4, RULE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(t)
    story.append(Spacer(1, 6))


def box(title, lines, bg=NOTE_BG):
    """A shaded 'remember this' box."""
    content = [Paragraph(f"<b>{title}</b>", S["cell"])]
    for ln in lines:
        content.append(Paragraph(ln, S["cell"], bulletText="•") if not ln.startswith("!") else Paragraph(ln[1:], S["cell"]))
    t = Table([[content]], colWidths=[17 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LEFTPADDING", (0, 0), (-1, -1), 9),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story.append(KeepTogether([t, Spacer(1, 8)]))


def table(rows, widths, header=True, bold_cells=(), zebra=True, align_right_from=None):
    data = []
    for i, row in enumerate(rows):
        cells = []
        for j, c in enumerate(row):
            style = S["cellb"] if (header and i == 0) or (i, j) in bold_cells else S["cell"]
            cells.append(Paragraph(str(c), style))
        data.append(cells)
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2),
          ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE), ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), SHADE))
    t.setStyle(TableStyle(st))
    story.append(KeepTogether([t, Spacer(1, 8)]))


def figure(name, width_cm, caption):
    path = os.path.join(FIG, name)
    img = Image(path)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width_cm * cm
    img.drawHeight = width_cm * cm * ratio
    story.append(KeepTogether([img, Paragraph(caption, S["caption"])]))


def f4(x):
    return f"{x:.4f}"


def pct(new, old):
    return f"{100 * (new - old) / old:+.1f}%"

