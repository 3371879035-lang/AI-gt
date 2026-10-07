from pathlib import Path
import json,re,hashlib
from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table
from docx.oxml.ns import qn

ROOT=Path(r'D:\AI+钢铁5\单包分类交付_20261007_203744')
WORK=ROOT/'report_work'
PACKAGE=ROOT/'staging/AIC-2026-53177580-求放过-复赛-张一涵'
DOCX=WORK/'report_authoring.docx'
TEX=WORK/'AIC-2026-53177580-技术方案.tex'
assert hashlib.sha256(DOCX.read_bytes()).hexdigest()==json.loads((WORK/'report_content_audit.json').read_text(encoding='utf-8'))['docx_sha256']
doc=Document(DOCX)

def escape_plain(text):
    mapping={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(mapping.get(c,c) for c in text)

def textext(text):
    # Automatic line breaks for filenames, paths, hashes, and actual URLs.
    pattern=r'--[a-z][a-z-]*|https?://[^，。；\s]+|[a-f0-9]{64}|[A-Za-z0-9][A-Za-z0-9_.+/-]*[./_][A-Za-z0-9_.+/-]*'
    result=[]; pos=0
    for m in re.finditer(pattern,text):
        result.append(escape_plain(text[pos:m.start()]))
        token=m.group(0)
        result.append(('\\url{' if token.startswith('http') else '\\nolinkurl{')+token+'}')
        pos=m.end()
    result.append(escape_plain(text[pos:]))
    return ''.join(result)

preamble=r'''% !TeX program = xelatex
% Standalone source; no external images or included project files.
% Authoring source is retained only in audit workspace; submitted report is PDF only.
\documentclass[UTF8,a4paper,zihao=5,fontset=fandol]{ctexart}
\usepackage[left=2.4cm,right=2.4cm,top=2.0cm,bottom=2.0cm,headheight=13pt,headsep=10pt,footskip=24pt]{geometry}
\usepackage{fontspec,array,longtable,xcolor,colortbl,xurl,hyperref,fancyhdr}
\setmainfont{TeX Gyre Termes}
\hypersetup{hidelinks,unicode=true,pdftitle={高炉铁次预测复赛技术方案},pdfauthor={求放过}}
\urlstyle{same}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[R]{\footnotesize 2026 第八届全球校园人工智能算法精英大赛}
\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0pt}
\setlength{\parindent}{2em}
\setlength{\parskip}{4pt}
\linespread{1.15}
\emergencystretch=1.5em
\ctexset{section={format=\large\bfseries,beforeskip=11pt,afterskip=6pt},subsection={format=\normalsize\bfseries,beforeskip=9pt,afterskip=5pt}}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.25}
\arrayrulecolor{gray!50}
\begin{document}
'''
parts=[preamble]
paragraph_no=0
for child in doc.element.body.iterchildren():
    if child.tag==qn('w:p'):
        para=Paragraph(child,doc)
        text=para.text
        if not text: continue
        style=para.style.name
        if style=='Title':
            parts.append('\n\\begin{center}\n{\\LARGE\\bfseries '+textext(text)+'}\n\\end{center}\n')
        elif style=='Heading 1':
            parts.append('\n\\section*{'+textext(text)+'}\n')
        elif style=='Heading 2':
            parts.append('\n\\subsection*{'+textext(text)+'}\n')
        elif paragraph_no in (1,2):
            parts.append('\n\\begin{center}'+textext(text)+'\\end{center}\n')
        else:
            parts.append('\n'+textext(text)+'\n\n')
        paragraph_no+=1
    elif child.tag==qn('w:tbl'):
        t=Table(child,doc)
        assert len(t.columns)==4
        parts.append(r'''\begingroup
\fontsize{9}{11}\selectfont
\setlength{\parskip}{0pt}
\begin{longtable}{|p{2.9cm}|p{2.85cm}|p{2.85cm}|p{6.35cm}|}
\hline
''')
        for i,row in enumerate(t.rows):
            vals=[textext(c.text) for c in row.cells]
            if i==0: vals=['\\textbf{'+s+'}' for s in vals]
            parts.append(' & '.join(vals)+r' \\ \hline'+'\n')
            if i==0:
                parts.append('\\endfirsthead\n\\hline\n'+' & '.join(vals)+r' \\ \hline'+'\n\\endhead\n')
        parts.append('\n\\end{longtable}\n\\endgroup\n')
parts.append('\n\\end{document}\n')
TEX.write_text(''.join(parts),encoding='utf-8')
print(json.dumps({'tex':str(TEX),'source_docx_sha256':hashlib.sha256(DOCX.read_bytes()).hexdigest(),'tex_sha256':hashlib.sha256(TEX.read_bytes()).hexdigest(),'standalone':True},ensure_ascii=False,indent=2))

