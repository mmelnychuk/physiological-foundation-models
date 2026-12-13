"""Small helper for building the study PDFs with reportlab (no LaTeX needed).

Used by chronos-pupil-breathing/paper/make_study_A_pdf.py and
ubm-eeg-breathing/paper/make_study_B_pdf.py. Fonts: DejaVu Serif, which ships with matplotlib.
"""
import os

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

_TTF = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
for name, fn in [("Serif", "DejaVuSerif.ttf"), ("Serif-Bold", "DejaVuSerif-Bold.ttf"),
                 ("Serif-Italic", "DejaVuSerif-Italic.ttf"), ("Serif-BoldItalic", "DejaVuSerif-BoldItalic.ttf")]:
    pdfmetrics.registerFont(TTFont(name, os.path.join(_TTF, fn)))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic", boldItalic="Serif-BoldItalic")

PAGE_W, PAGE_H = A4
MARGIN = 20 * mm
TEXT_W = PAGE_W - 2 * MARGIN

S = {
    "title": ParagraphStyle("title", fontName="Serif-Bold", fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=8),
    "author": ParagraphStyle("author", fontName="Serif", fontSize=11, leading=14, alignment=TA_CENTER, spaceAfter=2),
    "affil": ParagraphStyle("affil", fontName="Serif-Italic", fontSize=8.5, leading=11, alignment=TA_CENTER, spaceAfter=10),
    "abs_head": ParagraphStyle("abs_head", fontName="Serif-Bold", fontSize=10, leading=13, alignment=TA_LEFT, spaceAfter=3),
    "abstract": ParagraphStyle("abstract", fontName="Serif", fontSize=9, leading=12.2, alignment=TA_JUSTIFY, spaceAfter=4),
    "h1": ParagraphStyle("h1", fontName="Serif-Bold", fontSize=12, leading=15, spaceBefore=10, spaceAfter=4, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Serif-Bold", fontSize=10, leading=13, spaceBefore=6, spaceAfter=2, keepWithNext=1),
    "body": ParagraphStyle("body", fontName="Serif", fontSize=9.6, leading=13, alignment=TA_JUSTIFY, spaceAfter=5),
    "left": ParagraphStyle("left", fontName="Serif", fontSize=9.6, leading=13, alignment=TA_LEFT, spaceAfter=5),
    "bullet": ParagraphStyle("bullet", fontName="Serif", fontSize=9.6, leading=13, alignment=TA_JUSTIFY, leftIndent=12,
                             bulletIndent=2, spaceAfter=2.5),
    "caption": ParagraphStyle("caption", fontName="Serif", fontSize=8.2, leading=10.6, alignment=TA_JUSTIFY, spaceBefore=3,
                              spaceAfter=9, textColor=colors.HexColor("#222222")),
    "cell": ParagraphStyle("cell", fontName="Serif", fontSize=8.2, leading=10.2),
    "cellb": ParagraphStyle("cellb", fontName="Serif-Bold", fontSize=8.2, leading=10.2),
    "ref": ParagraphStyle("ref", fontName="Serif", fontSize=8.4, leading=11, leftIndent=14, firstLineIndent=-14, spaceAfter=3.5,
                          alignment=TA_LEFT),
    "note": ParagraphStyle("note", fontName="Serif-Italic", fontSize=8.4, leading=11, alignment=TA_JUSTIFY, spaceAfter=5),
}


def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def figure(path, caption, width_frac=1.0, max_h_mm=None):
    """Image scaled to a fraction of the text width (aspect ratio kept) with a numbered caption underneath."""
    w0, h0 = ImageReader(path).getSize()
    w = TEXT_W * width_frac
    h = w * h0 / w0
    if max_h_mm and h > max_h_mm * mm:
        h = max_h_mm * mm
        w = h * w0 / h0
    img = Image(path, width=w, height=h)
    img.hAlign = "CENTER"
    return KeepTogether([img, Paragraph(caption, S["caption"])])


def table(rows, col_widths_mm, header_rows=1, caption=None, zebra=True):
    data = [[c if not isinstance(c, str) else Paragraph(c, S["cellb"] if r < header_rows else S["cell"]) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in col_widths_mm], repeatRows=header_rows, hAlign="CENTER")
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
          ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.5, colors.black),
          ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("TOPPADDING", (0, 0), (-1, -1), 2),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for r in range(header_rows, len(rows)):
            if (r - header_rows) % 2 == 1:
                st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f2f2f2")))
    t.setStyle(TableStyle(st))
    out = [t]
    if caption:
        out = [Paragraph(caption, S["caption"]), t, Spacer(1, 8)]
    return KeepTogether(out)


def abstract_box(text_paragraphs, keywords=None):
    inner = [Paragraph("Abstract", S["abs_head"])] + [Paragraph(t, S["abstract"]) for t in text_paragraphs]
    if keywords:
        inner.append(Spacer(1, 4))
        inner.append(Paragraph("<b>Keywords:</b> " + keywords, S["abstract"]))
    t = Table([[inner]], colWidths=[TEXT_W - 10 * mm], hAlign="CENTER")
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#555555")),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f7f7f7")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return t


def build(out_path, story, running_title, pdf_title, author="Michael Melnychuk"):
    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Serif-Italic", 7.5)
        canvas.setFillColor(colors.HexColor("#555555"))
        if doc.page > 1:
            canvas.drawString(MARGIN, PAGE_H - 12 * mm, running_title)
        canvas.drawRightString(PAGE_W - MARGIN, 10 * mm, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(out_path, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=18 * mm,
                            bottomMargin=17 * mm, title=pdf_title, author=author, subject=pdf_title)
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)


__all__ = ["P", "bullets", "figure", "table", "abstract_box", "build", "S", "Spacer", "PageBreak", "TEXT_W", "mm"]
