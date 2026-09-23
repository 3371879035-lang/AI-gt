from __future__ import annotations
from pathlib import Path
import base64,hashlib,zipfile

ROOT=Path(__file__).resolve().parent
ART={
 'V9':('f605f06f51a8e96618f243931dac5820ef4ae89c7e83c29db790a98d1a6b88bc','5a6cb4ecb3f0cf04ed6e4ba3ec1de60731ea37d5e6ccf6fec903f160418505c9'),
 'V10':('72da38b63eda4092fe59e2da6596338c16d7b124d2630c303efab11302615246','f46b1666bedae15fcfd38c61f26b799591b546d4bd5f2f9975347fd19a987e35')
}
for name,(zsha,csha) in ART.items():
    d=ROOT/name; z=base64.b64decode((d/'submission.zip.b64').read_text().strip())
    assert hashlib.sha256(z).hexdigest()==zsha
    (d/'submission.zip').write_bytes(z)
    with zipfile.ZipFile(d/'submission.zip') as f:
        assert f.namelist()==['result.csv']
        c=f.read('result.csv')
    assert hashlib.sha256(c).hexdigest()==csha
    (d/'result.csv').write_bytes(c)
print('restored and verified V9/V10 exact submission artifacts')
