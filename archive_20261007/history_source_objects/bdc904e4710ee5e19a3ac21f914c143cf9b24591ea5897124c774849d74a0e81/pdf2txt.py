from pathlib import Path
from pypdf import PdfReader
for p in Path(r'X:\work\repro').glob('*.pdf'):
    try:
        r = PdfReader(str(p))
        txt = '\n'.join((pg.extract_text() or '') for pg in r.pages)
        out = p.with_suffix('.txt')
        out.write_text(txt, encoding='utf-8')
        print('OK', p.name.encode('unicode_escape').decode('ascii')[:60], 'pages', len(r.pages), 'chars', len(txt))
    except Exception as e:
        print('ERR', p.name.encode('unicode_escape').decode('ascii')[:60], e)
