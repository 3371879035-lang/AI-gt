from __future__ import annotations
from pathlib import Path
import base64, hashlib, zipfile

ROOT = Path(__file__).resolve().parent
EXPECTED_ZIP = '554d61d97e71b0b7fbd3e0f81ca0af89479081dd5356942304a2afec5162c343'
EXPECTED_RESULT = '9d46b949fb8786a526adb4475955abe17cad0d1e27199d7ce090580974b5533a'

def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

z = base64.b64decode((ROOT / 'submission.zip.b64').read_text().strip())
assert sha256(z) == EXPECTED_ZIP
(ROOT / 'submission.zip').write_bytes(z)
with zipfile.ZipFile(ROOT / 'submission.zip') as f:
    assert f.namelist() == ['result.csv']
    result = f.read('result.csv')
assert sha256(result) == EXPECTED_RESULT
(ROOT / 'result.csv').write_bytes(result)
print('restored submission.zip and result.csv')
