from pypdf import PdfReader
r = PdfReader(r'X:\work\repro\技术方案.pdf')
t = '\n'.join((p.extract_text() or '') for p in r.pages)
print('pages:', len(r.pages), 'chars:', len(t))
cn = sum(1 for c in t if '\u4e00' <= c <= '\u9fff')
print('chinese chars in pdf:', cn)
print('first 120 chars:', t[:120].encode('unicode_escape').decode('ascii')[:200])
