from __future__ import annotations
from pathlib import Path
import hashlib,zipfile
ROOT=Path(__file__).resolve().parent
z=ROOT/'submission.zip'
assert hashlib.sha256(z.read_bytes()).hexdigest()=='8d3548ad47327fabc0889d571b9dc23afcdf080bb112b2174d9c504d3e15c274'
with zipfile.ZipFile(z) as f:
    assert f.namelist()==['result.csv']
    assert f.testzip() is None
    c=f.read('result.csv')
assert hashlib.sha256(c).hexdigest()=='660db5e4b654d141ede407c6bc62ac8613c4a38c9b1e072e3c2841058b619a2c'
(ROOT/'result.csv').write_bytes(c)
print('V13 submission artifact verified and result.csv restored')
