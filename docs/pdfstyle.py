"""Shared reportlab styles for the MLTiming PDFs (make_guide.py)."""
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer,
                                Table, TableStyle, ListFlowable, ListItem)

F = '/usr/share/fonts/truetype/dejavu/'
pdfmetrics.registerFont(TTFont('Sans', F + 'DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('Sans-Bold', F + 'DejaVuSans-Bold.ttf'))
pdfmetrics.registerFont(TTFont('Sans-Italic', F + 'DejaVuSans-Oblique.ttf'))
pdfmetrics.registerFont(TTFont('Mono', F + 'DejaVuSansMono.ttf'))
pdfmetrics.registerFontFamily('Sans', normal='Sans', bold='Sans-Bold', italic='Sans-Italic', boldItalic='Sans-Bold')

INK = colors.HexColor('#0b0b0b')
MUTED = colors.HexColor('#52514e')
RULE = colors.HexColor('#d9d8d4')
ACCENT = colors.HexColor('#2a78d6')
CODEBG = colors.HexColor('#f3f2ef')
HEADBG = colors.HexColor('#e9eef6')

W = A4[0] - 40 * mm          # text width

ST = {
    'title': ParagraphStyle('title', fontName='Sans-Bold', fontSize=20, leading=25, textColor=INK, spaceAfter=4),
    'subtitle': ParagraphStyle('subtitle', fontName='Sans', fontSize=10.5, leading=15, textColor=MUTED,
                               spaceAfter=14),
    'h1': ParagraphStyle('h1', fontName='Sans-Bold', fontSize=14, leading=18, textColor=INK, spaceBefore=12,
                         spaceAfter=6, keepWithNext=1),
    'h2': ParagraphStyle('h2', fontName='Sans-Bold', fontSize=11, leading=14, textColor=INK, spaceBefore=8,
                         spaceAfter=4, keepWithNext=1),
    'body': ParagraphStyle('body', fontName='Sans', fontSize=9.3, leading=13.6, textColor=INK, alignment=TA_LEFT,
                           spaceAfter=5),
    'small': ParagraphStyle('small', fontName='Sans', fontSize=8, leading=11, textColor=MUTED, spaceAfter=4),
    'cell': ParagraphStyle('cell', fontName='Sans', fontSize=8.2, leading=10.8, textColor=INK),
    'cellb': ParagraphStyle('cellb', fontName='Sans-Bold', fontSize=8.2, leading=10.8, textColor=INK),
    'code': ParagraphStyle('code', fontName='Mono', fontSize=7.8, leading=10.2, textColor=INK),
    'caption': ParagraphStyle('caption', fontName='Sans-Italic', fontSize=8, leading=11, textColor=MUTED,
                              spaceBefore=2, spaceAfter=10),
}


def P(text, style='body'):
    return Paragraph(text, ST[style])


def code(text):
    t = Table([[Preformatted(text.strip('\n'), ST['code'])]], colWidths=[W])
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), CODEBG), ('LEFTPADDING', (0, 0), (-1, -1), 7),
                           ('RIGHTPADDING', (0, 0), (-1, -1), 7), ('TOPPADDING', (0, 0), (-1, -1), 5),
                           ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
    return KeepTogether([t, Spacer(1, 6)])


def bullets(items, style='body'):
    return ListFlowable([ListItem(P(i, style), leftIndent=10, value='•') for i in items], bulletType='bullet',
                        start='•', leftIndent=12, bulletFontName='Sans', bulletColor=ACCENT, bulletFontSize=8)


def table(rows, widths, bold_rows=(), header=True):
    """rows: lists of strings (Paragraph markup allowed). widths: fractions of the text width."""
    data = [[P(c, 'cellb' if (header and i == 0) or i in bold_rows else 'cell') for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if header else 0)
    st = [('LINEBELOW', (0, 0), (-1, -1), 0.4, RULE), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
          ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
          ('LEFTPADDING', (0, 0), (-1, -1), 4), ('RIGHTPADDING', (0, 0), (-1, -1), 4)]
    if header:
        st += [('BACKGROUND', (0, 0), (-1, 0), HEADBG), ('LINEBELOW', (0, 0), (-1, 0), 0.8, MUTED)]
    t.setStyle(TableStyle(st))
    return KeepTogether([t, Spacer(1, 8)])


def figure(path, width_frac=1.0, caption=None):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize()
    w = W * width_frac
    out = [Image(path, width=w, height=w * ih / iw)]
    if caption:
        out.append(P(caption, 'caption'))
    return KeepTogether(out)


def build(path, story, title, author='MLTiming'):
    def deco(c, doc):
        c.saveState()
        c.setFont('Sans', 7.5)
        c.setFillColor(MUTED)
        c.drawString(20 * mm, 12 * mm, title)
        c.drawRightString(A4[0] - 20 * mm, 12 * mm, str(doc.page))
        c.restoreState()
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                            bottomMargin=20 * mm, title=title, author=author)
    doc.build(story, onFirstPage=deco, onLaterPages=deco)


__all__ = ['P', 'code', 'bullets', 'table', 'figure', 'build', 'PageBreak', 'Spacer', 'ST', 'W']
