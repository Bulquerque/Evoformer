"""Typeset the editable article from the manuscript and generated tables."""
import csv
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
doc = Document()
section = doc.sections[0]
section.page_width, section.page_height = Cm(21), Cm(29.7)
section.left_margin, section.right_margin = Cm(3), Cm(2)
section.top_margin, section.bottom_margin = Cm(2.7), Cm(2.25)
section.different_first_page_header_footer = True
doc.core_properties.author = 'Hugo Penna de Bediaga Hickman'
doc.core_properties.title = (ROOT / 'artigo.txt').read_text('utf8').splitlines()[0][2:]


def write(p, text, size, line, after=0, align=0, italic=False, before=0):
    f = p.paragraph_format
    f.space_before, f.space_after = Pt(before), Pt(after)
    f.line_spacing, p.alignment = Pt(line), align
    r = p.add_run(text)
    r.font.name = 'Liberation Serif'
    r.font.size, r.italic, r.bold = Pt(size), italic, False
    r.font.color.rgb = RGBColor(0, 0, 0)
    return r


header = section.header.paragraphs[0]
header.style = "Normal"
header.paragraph_format.tab_stops.add_tab_stop(Cm(15.9), 2)
write(header, 'EVOFORMER     /     Hugo Penna de Bediaga Hickman\t', 9, 12)
field = OxmlElement('w:fldSimple')
field.set(qn('w:instr'), 'PAGE')
header._p.append(field)


def rows(key):
    with (ROOT/(key+'.csv')).open(encoding='utf8') as inp:
        yield from csv.reader(inp)


def table(key):
    widths = dict(adaptive=[2.6,2.2,2.2,2.2,2.2,2.5,2.1],bases38=[3.1,2.1,1.1,6,3.7],cpu=[3,2.6,2.6,2.6,2.6,2.6], datasets=[3.4,1.5,1.2,9.9], ranking=[5.5,2.4,2.4,2.6,3.1], tests=[6.9,3,2.5,3.6])[key]
    t = doc.add_table(0, len(widths))
    t.autofit = False
    for c, w in zip(t.columns, widths):
        c.width = Cm(w)
    for i, row in enumerate(rows(key)):
        for j, (cell, label) in enumerate(zip(t.add_row().cells, row)):
            cell.width = Cm(widths[j])
            write(cell.paragraphs[0], label, 8.7 if key=="adaptive" else 9.7, 15, align=2 if j and not (key=="datasets" and j==3) and not (key=="bases38" and j>=3) else 0)
            if not i or row[0] in ('Piloto','Extensão','Média','Friedman'):
                shade = OxmlElement('w:shd')
                shade.set(qn('w:fill'), 'DEDEDE' if not i else 'EFEFEF')
                cell._tc.get_or_add_tcPr().append(shade)


for page, block in enumerate((ROOT/'artigo.txt').read_text('utf8').split('\n---\n'), 1):
    legacy_page = page if page<=23 else (page-3 if page>26 else 22)
    for i, raw in enumerate(block.strip().splitlines()):
        key, _, text = raw.partition(' ')
        if key == '!' and text in ('datasets','tests','ranking','cpu','adaptive','bases38'):
            table(text)
            continue
        p = doc.add_paragraph()
        if page > 1 and not i:
            p.paragraph_format.page_break_before = True
        if key == '!':
            p.alignment = 1
            p.add_run().add_picture(str(ROOT/(text+'.png')),width=Cm(12.9 if text=="novas_bases_longas" else 14.0 if text=="extensao_guarda" else 13.5 if legacy_page in (19,23) else 14.5 if legacy_page in (13,18) else 15.6))
        elif key == '#':
            write(p,text.replace("e evolução","\ne evolução"),18,22,8,1)
        elif key == '@':
            write(p,text,11,14,13,1,True)
        elif key == '=':
            write(p,text,13,16,2,1)
        elif key == ':':
            write(p,text,9.8,12,6,int(page==1),before=3)
        elif key in ('##','###'):
            p.style = 'Heading 1' if key=='##' else 'Heading 2'
            size = 16 if key=='##' and page!=1 else 13.5
            write(p,text,size,size+4,6,before=5 if i else 0)
        elif key == '>':
            write(p,text,12,17,7,1,True)
        elif key == '~':
            write(p,text,10 if legacy_page==26 else 11.5,12.5 if legacy_page==26 else 16,5,0 if legacy_page==26 else 3)
        else:
            p.paragraph_format.first_line_indent = Cm(1.25)
            dense = legacy_page in (2,3,4,5,6,7,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25)
            write(p,raw,11.5 if dense else 12,16 if dense else 18,7,3)
doc.save(ROOT/'Evoformer_Artigo.docx')
