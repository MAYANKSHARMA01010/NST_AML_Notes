"""Rebuild the AML quiz PDFs and Markdown from the captured, sanitized source.

Dependencies: reportlab, beautifulsoup4, pillow, markdownify, pylatexenc.
Run from the repository root. No portal login or network access is needed.
"""
import json
import re
import unicodedata
from html import escape
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString
from markdownify import markdownify
from PIL import Image as PILImage
from pylatexenc.latex2text import LatexNodes2Text
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / '05_Exam_Prep/Past_Assessments'
WIDTH = A4[0] - 88
LATEX = LatexNodes2Text()


def clean_html(html):
    soup = BeautifulSoup(html, 'html.parser')
    for k in soup.select('.katex'):
        annotation = k.select_one('annotation')
        if annotation:
            formula = unicodedata.normalize('NFKC', LATEX.latex_to_text(annotation.get_text()))
            k.replace_with(' ' + formula + ' ')
    seen = set()
    for img in list(soup.select('img')):
        src = img.get('src', '')
        if 'ckeditor_uploads' not in src or src in seen:
            img.decompose()
        else:
            seen.add(src)
            img.attrs = {'src': 'assets/' + src.rsplit('/', 1)[1], 'alt': 'Original question figure'}
    for e in list(soup.select('svg, button, script, style')):
        e.decompose()
    for text in list(soup.find_all(string=True)):
        if text.strip() == 'Click to enlarge':
            text.extract()
    for e in soup.find_all(True):
        if e.name != 'img':
            e.attrs = {}
    return str(soup).replace('Explanation:', 'Explanation: ')


def capture():
    """One-time import of DOM question blocks, excluding personal results."""
    specs = [
        ('contest', 'Contest_01_2026_Quiz_Solutions', 'Contest 1 - 2024 Batch',
         '25 September 2026', 'bsny397f77pj', 30),
        ('mid', 'Mid_Sem_2026_Quiz_Solutions', 'Mid-Semester Part 2 - MCQs + Puzzles',
         '15 October 2026', 'qsf5vno31q0z', 24),
    ]
    datasets = []
    for name, stem, title, date, aid, count in specs:
        questions = []
        blocks = json.loads((ROOT / f'tmp/pdfs/{name}_blocks.json').read_text())
        assert len(blocks) == count
        for n, html in enumerate(blocks, 1):
            soup = BeautifulSoup(html, 'html.parser')
            question = clean_html(str(soup.select_one('.sc-11010950-3')))
            options = []
            answer = None
            for i, opt in enumerate(soup.select('.sc-10b94b5a-4')):
                label = chr(65 + i)
                options.append({'label': label, 'html': clean_html(str(opt.select_one('.sc-10b94b5a-1')))})
                if 'CORRECT' in opt.get('type', ''):
                    answer = label
            if not options:
                answer = soup.select_one('.sc-9a6d3142-4').get_text().split(':', 1)[1].strip()
            explanation = soup.select_one('.sc-10b94b5a-3')
            explanation = clean_html(str(explanation)) if explanation else ''
            questions.append({'number': n, 'prompt_html': question, 'options': options,
                              'answer': answer, 'explanation_html': explanation})
        datasets.append({'stem': stem, 'title': title, 'date': date,
                         'source': f'https://my.newtonschool.co/course/hw9744p7cdhu/assessment/{aid}',
                         'questions': questions})
    (DEST / 'quiz_source.json').write_text(json.dumps(datasets, ensure_ascii=False, indent=2) + '\n')


NOTES = {
    ('Contest_01_2026_Quiz_Solutions', 7):
        'Study explanation (added): A-2 uses forward selection to add three features; '
        'B-3 uses backward elimination to remove three; C-4 removes redundant correlated inputs; '
        'D-1 screens by variance. The portal displays the correct option but no explanation.',
    ('Contest_01_2026_Quiz_Solutions', 24):
        'Study clarification: the fitted value at the observed x = 4 is uniquely 4. '
        'The coefficients are not unique: any pair with 4m + c = 4 minimizes squared error. '
        'Predictions at other x values are not identified by these data.',
    ('Mid_Sem_2026_Quiz_Solutions', 1):
        'Study clarification: use categorical cross-entropy with Softmax for this joint multiclass model. '
        'Softmax coefficients describe log probability ratios relative to another class. Repeated '
        'observations from one person also require group-aware splitting and attention to dependence.',
    ('Mid_Sem_2026_Quiz_Solutions', 15):
        'Study clarification: positive diagonal entries alone do not prove an arbitrary matrix is '
        'invertible. Here the displayed matrix is diagonal, diag(6, 2, 4), so its determinant is 48.',
}


def normal(s):
    return s.replace('\u2013', '-').replace('\u2014', '-').replace('\u2011', '-').replace('\u00a0', ' ')


def blocks(html):
    """Convert sanitized HTML to a stream of text, tables and original figures."""
    soup = BeautifulSoup(html, 'html.parser')
    result, pending = [], []

    def flush():
        text = re.sub(r'\s+', ' ', ''.join(pending)).strip()
        pending.clear()
        if text:
            result.append(('text', normal(text)))

    def walk(e):
        if isinstance(e, NavigableString):
            pending.append(str(e))
        elif e.name == 'img':
            flush()
            result.append(('image', e['src']))
        elif e.name == 'table':
            flush()
            result.append(('table', [[normal(c.get_text(' ', strip=True)) for c in r.find_all(['td', 'th'])]
                                     for r in e.find_all('tr')]))
        elif e.name == 'br':
            flush()
        else:
            is_block = e.name in ['p', 'div', 'li', 'ul', 'ol', 'h1', 'h2', 'h3']
            if is_block:
                flush()
            if e.name == 'li':
                pending.append('• ')
            for child in e.children:
                walk(child)
            if is_block:
                flush()
    for child in soup.children:
        walk(child)
    flush()
    return result


def build():
    # Arial Unicode covers the mathematical symbols and Greek in the source.
    font = Path('/Library/Fonts/Arial Unicode.ttf')
    if not font.exists():
        font = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    pdfmetrics.registerFont(TTFont('Quiz', str(font)))
    body = ParagraphStyle('body', fontName='Quiz', fontSize=10.2, leading=15, spaceAfter=7)
    small = ParagraphStyle('small', parent=body, fontSize=8.5, leading=12)
    heading = ParagraphStyle('heading', parent=body, fontSize=17, leading=22, spaceAfter=13,
                             textColor=colors.HexColor('#163653'), keepWithNext=True)
    subheading = ParagraphStyle('subheading', parent=body, fontSize=12, leading=17,
                                textColor=colors.HexColor('#163653'), spaceBefore=10, keepWithNext=True)
    solution = ParagraphStyle('solution', parent=body, backColor=colors.HexColor('#edf5f2'),
                              borderPadding=8, spaceBefore=8, spaceAfter=12)

    def para(text, style=body):
        return Paragraph(escape(text), style)

    def flow(html):
        out = []
        for kind, value in blocks(html):
            if kind == 'text':
                out.append(para(value))
            elif kind == 'image':
                path = DEST / value
                with PILImage.open(path) as image:
                    w, h = image.size
                scale = min(WIDTH / w, 240 / h, 0.75)
                out.extend([Image(str(path), width=w * scale, height=h * scale, hAlign='LEFT'), Spacer(1, 10)])
            else:
                cols = max(map(len, value))
                table = Table([[para(c, small) for c in r] for r in value],
                              colWidths=[WIDTH / cols] * cols, repeatRows=1, hAlign='LEFT')
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#edf1f5')),
                    ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#b7c3cd')),
                    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                    ('LEFTPADDING', (0, 0), (-1, -1), 7),
                    ('TOPPADDING', (0, 0), (-1, -1), 6),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                ]))
                out.extend([table, Spacer(1, 10)])
        return out

    datasets = json.loads((DEST / 'quiz_source.json').read_text())
    for data in datasets:
        stem = data['stem']
        md = [f"# AML - {data['title']}", f"Date: {data['date']} · {len(data['questions'])} questions",
              f"Source: [Newton School quiz review]({data['source']})",
              'Archived 11 December 2026. Original question order, options, figures and portal answers are preserved. '
              'Personal selections and scores are omitted. Additional study notes are explicitly labelled.',
              '## Quick answer key',
              '| Question | Answer |\n| :--- | :--- |\n' + '\n'.join(f"| {q['number']} | {q['answer']} |" for q in data['questions'])]
        story = [para('ADVANCED MACHINE LEARNING', small), para(data['title'], heading),
                 para(f"{data['date']} | {len(data['questions'])} questions"),
                 para('Past quiz archive - questions, original figures, answer key and explanations', subheading),
                 para('Archived 11 December 2026. Personal selections and scores are omitted. '
                      'Portal explanations are retained; added study notes are clearly labelled.'),
                 para('Source: ' + data['source'], small), para('Quick answer key', subheading)]
        keyrows = []
        for i in range(0, len(data['questions']), 5):
            keyrows.append([para(f"Q{q['number']}: {q['answer']}", small) for q in data['questions'][i:i+5]])
        story.append(Table(keyrows, colWidths=[WIDTH / 5] * 5, hAlign='LEFT', style=[
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#edf1f5')),
            ('TOPPADDING', (0, 0), (-1, -1), 8), ('BOTTOMPADDING', (0, 0), (-1, -1), 8)]))
        for q in data['questions']:
            n = q['number']
            story.extend([PageBreak(), para(f"Question {n} of {len(data['questions'])}", heading)])
            story.extend(flow(q['prompt_html']))
            md.extend([f'## Question {n}', markdownify(q['prompt_html'], heading_style='ATX').strip()])
            for opt in q['options']:
                text = ' '.join(v for kind, v in blocks(opt['html']) if kind == 'text')
                story.append(para(f"{opt['label']}. {text}"))
                md.append(f"**{opt['label']}.** {markdownify(opt['html']).strip()}")
            story.append(para('Correct answer: ' + q['answer'], solution))
            md.append('**Correct answer: ' + q['answer'] + '**')
            if q['explanation_html']:
                story.append(para('Portal explanation', subheading))
                story.extend(flow(q['explanation_html']))
                md.extend(['### Portal explanation', markdownify(q['explanation_html']).strip()])
            note = NOTES.get((stem, n))
            if note:
                story.append(para(note, solution))
                md.append('> ' + note)
        (DEST / (stem + '.md')).write_text('\n\n'.join(md) + '\n')

        def footer(canvas, doc):
            canvas.setFont('Quiz', 8)
            canvas.setFillColor(colors.HexColor('#567080'))
            canvas.drawString(44, 27, 'AML | ' + data['title'])
            canvas.drawRightString(A4[0] - 44, 27, str(doc.page))
        doc = SimpleDocTemplate(str(DEST / (stem + '.pdf')), pagesize=A4,
                                rightMargin=44, leftMargin=44, topMargin=42, bottomMargin=48,
                                title='AML - ' + data['title'], author='AML Study Archive')
        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        print(stem, len(data['questions']), 'questions')


if __name__ == '__main__':
    import sys
    if '--capture' in sys.argv:
        capture()
    build()
