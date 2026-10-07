from __future__ import annotations
from pathlib import Path
import base64, gzip, hashlib, zipfile

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    'v1_csv': 'a497219d4cf12f147823790df47b2af16e4e9a8cb3ba0ff587fc3b8fdc06d97d',
    'submission_zip': 'b93be3a430eb296c64bda826f5a878de269e6f81d84793c838a8e63343f63213',
    'result_csv': '84392205c6f9114f954826db6874c4339e0017dcb470ad6e065dc53fe8d0da68',
}
def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()
v1 = gzip.decompress(base64.b64decode((ROOT / 'v1_reference_result.csv.gz.b64').read_text().strip()))
assert sha256(v1) == EXPECTED['v1_csv']
(ROOT / 'v1_reference_result.csv').write_bytes(v1)
z = base64.b64decode((ROOT / 'submission.zip.b64').read_text().strip())
assert sha256(z) == EXPECTED['submission_zip']
(ROOT / 'submission.zip').write_bytes(z)
with zipfile.ZipFile(ROOT / 'submission.zip') as f:
    assert f.namelist() == ['result.csv']
    result = f.read('result.csv')
assert sha256(result) == EXPECTED['result_csv']
(ROOT / 'result.csv').write_bytes(result)
print('restored v1_reference_result.csv, submission.zip, result.csv')
