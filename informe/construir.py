"""Genera el informe en Word (TF_CNN_Hojas_PlantVillage.docx) a partir de informe.md.

Usa la misma carátula y el mismo formato APA de la Práctica Calificada 3.
Uso: python construir.py        Requiere: pandoc, python-docx y Microsoft Word (para el índice).
Antes: python imagenes_codigo.py (imágenes de código) y las capturas de img/.
"""
import os
import subprocess
import sys
import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

PANDOC = r"C:\Users\Luis\tfenv\Lib\site-packages\pypandoc\files\pandoc.exe"
AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(AQUI)
SALIDA = os.path.join(AQUI, "TF_CNN_Hojas_PlantVillage.docx")
CONTROL = sys.argv[1] if len(sys.argv) > 1 else ""      # PDF de control opcional

TITULO = ("RED NEURONAL CONVOLUCIONAL EN KERAS PARA EL DIAGNÓSTICO DE ENFERMEDADES EN HOJAS DE TOMATE "
          "CON PLANTVILLAGE: PRUEBA DE LAS CONJETURAS DE LA PRÁCTICA CALIFICADA 3")
INTEGRANTES = ["Gonzales Sandoval, Luis Felix", "Castro Villegas, Pedro Ignacio", "Huarache Arrieta, Walter Hugo"]
CARATULA = ([("UNIVERSIDAD NACIONAL DE PIURA", 18, True, False),
             ("FACULTAD DE INGENIERÍA INDUSTRIAL", 13, True, False),
             ("ESCUELA PROFESIONAL DE INGENIERÍA INFORMÁTICA", 13, True, False),
             ("<logo>", 0, False, False),
             ("“Año de la Esperanza y el Fortalecimiento de la Democracia”", 12, False, True),
             ("", 12, False, False),
             ("Tema:", 12, True, False), (TITULO, 14, True, False),
             ("Curso:", 12, True, False), ("Introducción a la Inteligencia Artificial", 12, False, False),
             ("Docente:", 12, True, False), ("Criollo Gonzales, Pedro A.", 12, False, False),
             ("Integrantes:", 12, True, False)]
            + [(n, 12, False, False) for n in INTEGRANTES]
            + [("", 12, False, False), ("Piura, Perú", 12, True, False), ("2026", 12, True, False)])

# ------------------------------------------------------------------ pandoc: markdown -> docx
subprocess.run([PANDOC, "informe.md", "-f", "markdown", "-o", "_crudo.docx", "--reference-doc=_ref.docx",
                "--syntax-highlighting=none", "--resource-path=.;.."], check=True)
d = docx.Document("_crudo.docx")
TNR = "Times New Roman"


def fuente(estilo, tam=12, bold=None, italic=None, nombre=TNR, color=True):
    f = estilo.font
    f.name, f.size = nombre, Pt(tam)
    rpr = estilo.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), nombre)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        rf.attrib.pop(qn(a), None)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color:
        f.color.rgb = RGBColor(0, 0, 0)


def parrafo(estilo, sangria=None, interlineado=2.0, antes=0, despues=0, alin=None, colgante=None):
    pf = estilo.paragraph_format
    pf.first_line_indent = sangria
    if colgante is not None:
        pf.left_indent, pf.first_line_indent = colgante, -colgante
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = interlineado
    pf.space_before, pf.space_after = Pt(antes), Pt(despues)
    if alin is not None:
        pf.alignment = alin


st = d.styles
nombres = [s.name for s in st]
for nombre in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text"):
    if nombre in nombres:
        fuente(st[nombre])
        parrafo(st[nombre], sangria=Cm(1.27) if nombre in ("Body Text", "First Paragraph") else None,
                interlineado=1.5 if nombre in ("Compact", "Block Text") else 2.0)
if "Block Text" in nombres:
    st["Block Text"].paragraph_format.left_indent = Cm(1.27)
for nombre, alin, it in (("Heading 1", WD_ALIGN_PARAGRAPH.CENTER, False), ("Heading 2", WD_ALIGN_PARAGRAPH.LEFT, False),
                         ("Heading 3", WD_ALIGN_PARAGRAPH.LEFT, True)):
    fuente(st[nombre], bold=True, italic=it)
    parrafo(st[nombre], interlineado=2.0, antes=6 if nombre != "Heading 1" else 0, despues=0, alin=alin)
    st[nombre].paragraph_format.keep_with_next = True
for nombre in nombres:
    if nombre in ("Rotulo", "RotuloTitulo"):
        fuente(st[nombre]); parrafo(st[nombre], sangria=Cm(0), antes=6 if nombre == "Rotulo" else 0)
        st[nombre].paragraph_format.keep_with_next = True
    elif nombre == "Nota":
        fuente(st[nombre], 10.5); parrafo(st[nombre], sangria=Cm(0), interlineado=1.5, despues=8)
    elif nombre == "Referencia":
        fuente(st[nombre]); parrafo(st[nombre], colgante=Cm(1.27))
    elif nombre in ("Source Code", "Verbatim Char"):
        fuente(st[nombre], 10 if nombre == "Verbatim Char" else 8.5, nombre="Consolas")
    elif nombre == "Hyperlink":
        fuente(st[nombre], color=False)

# Párrafos con imagen o ecuación: centrados, sin sangría, interlineado sencillo.
for p in d.paragraphs:
    xml = p._p.xml
    if "<m:oMathPara" in xml or "<w:drawing" in xml:
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
        pf.line_spacing = 1.0
        pf.space_before, pf.space_after = Pt(3), Pt(4)
        if "<w:drawing" in xml:
            pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf.keep_with_next = True


# Tablas en formato APA: solo líneas horizontales (arriba, bajo el encabezado y al final).
def bordes(pr, etiqueta, lados):
    caja = OxmlElement("w:tblBorders" if etiqueta == "w:tblPr" else "w:tcBorders")
    for lado in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{lado}")
        if lado in lados:
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8"); e.set(qn("w:color"), "000000")
        else:
            e.set(qn("w:val"), "nil")
        caja.append(e)
    viejo = pr.find(caja.tag)
    if viejo is not None:
        pr.remove(viejo)
    pr.append(caja)


for t in d.tables:
    tbl = t._tbl
    bordes(tbl.tblPr, "w:tblPr", ("top", "bottom"))
    ancho = tbl.tblPr.find(qn("w:tblW"))
    if ancho is None:
        ancho = OxmlElement("w:tblW"); tbl.tblPr.append(ancho)
    ancho.set(qn("w:type"), "pct"); ancho.set(qn("w:w"), "5000")
    for i, fila in enumerate(t.rows):
        for celda in fila.cells:
            if i == 0:
                bordes(celda._tc.get_or_add_tcPr(), "w:tcPr", ("bottom",))
            for p in celda.paragraphs:
                pf = p.paragraph_format
                pf.first_line_indent, pf.line_spacing = Cm(0), 1.15
                pf.space_before, pf.space_after = Pt(2), Pt(2)
                for r in p.runs:
                    r.font.size = Pt(10.5)
                    if i == 0:
                        r.bold = True

# Página A4, márgenes APA y número de página arriba a la derecha.
for s in d.sections:
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.54)
    s.header.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT


def campo(par, instr, texto=""):
    for tipo, val in (("begin", None), ("instr", instr), ("separate", None), ("text", texto), ("end", None)):
        r = OxmlElement("w:r")
        if tipo == "instr":
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = val
        elif tipo == "text":
            e = OxmlElement("w:t"); e.text = val
        else:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tipo)
        r.append(e)
        par._p.append(r)


campo(d.sections[0].header.paragraphs[0], " PAGE ", "1")
for r in d.sections[0].header.paragraphs[0].runs:
    r.font.name, r.font.size = TNR, Pt(12)

# Carátula e índice al inicio.
primero = d.paragraphs[0]


def antes(texto="", tam=12, bold=False, italic=False, alin=WD_ALIGN_PARAGRAPH.CENTER, estilo="Normal"):
    p = primero.insert_paragraph_before(style=estilo)
    p.alignment = alin
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(0)
    if texto:
        r = p.add_run(texto)
        r.font.size, r.bold, r.italic, r.font.name = Pt(tam), bold, italic, TNR
    return p


for t, s, bo, it in CARATULA:
    if t == "<logo>":
        p = antes()
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(18), Pt(12)
        p.add_run().add_picture("img/logo_unp.jpg", width=Cm(4.6))
    else:
        antes(t, s, bo, it)
antes().add_run().add_break(WD_BREAK.PAGE)
antes("Índice", 12, True)
campo(antes(alin=WD_ALIGN_PARAGRAPH.LEFT), ' TOC \\o "1-2" \\h \\z \\u ', "Actualice el índice: clic derecho → Actualizar campo.")
antes().add_run().add_break(WD_BREAK.PAGE)

d.core_properties.title = "CNN en Keras para hojas de tomate (PlantVillage) - Trabajo final IIA"
d.core_properties.author = "; ".join(INTEGRANTES)
d.save(SALIDA)
os.remove("_crudo.docx")
# Word actualiza el índice (números de página) y, si se pide, exporta un PDF de control.
subprocess.run(["pwsh", "-NoProfile", "-File", "word.ps1", SALIDA, CONTROL], check=True)
print("OK", SALIDA)
