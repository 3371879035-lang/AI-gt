from __future__ import annotations
from pathlib import Path
import base64,hashlib,zipfile
ROOT=Path(__file__).resolve().parent
z=base64.b64decode((ROOT/'artifacts'/'submission.zip.b64').read_text().strip())
assert hashlib.sha256(z).hexdigest()=='dc53ef89d7ad71c40c1479f48ee9ee1fc99a6ac8af5e90efe7203b5828192737'
(ROOT/'artifacts'/'submission.zip').write_bytes(z)
with zipfile.ZipFile(ROOT/'artifacts'/'submission.zip') as f:
    assert f.namelist()==['result.csv']
    c=f.read('result.csv')
assert hashlib.sha256(c).hexdigest()=='d9d3b493d773b0f9fd26b7cde36f94dfb6b28c8fa68dd5bbdf0ee610462400c5'
(ROOT/'artifacts'/'result.csv').write_bytes(c)
print('restored and verified exact V8 submission')
