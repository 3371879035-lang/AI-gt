from __future__ import annotations
from pathlib import Path
import base64,hashlib,zipfile

ROOT=Path(__file__).resolve().parent
ART={
 'V9':('f605f06f51a8e96618f243931dac5820ef4ae89c7e83c29db790a98d1a6b88bc','5a6cb4ecb3f0cf04ed6e4ba3ec1de60731ea37d5e6ccf6fec903f160418505c9'),
 'V10':('72da38b63eda4092fe59e2da6596338c16d7b124d2630c303efab11302615246','f46b1666bedae15fcfd38c61f26b799591b546d4bd5f2f9975347fd19a987e35')
}

def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

for name,(zsha,csha) in ART.items():
    d=ROOT/name
    b64_path=d/'submission.zip.b64'
    z=base64.b64decode(b64_path.read_text().strip(),validate=True)
    assert sha(z)==zsha,(name,'decoded b64 SHA mismatch')
    binary=d/'submission.zip'
    if binary.exists():
        assert binary.read_bytes()==z,(name,'binary ZIP differs from decoded b64')
    else:
        binary.write_bytes(z)
    with zipfile.ZipFile(binary) as f:
        assert f.namelist()==['result.csv'],(name,'unexpected ZIP members')
        bad=f.testzip()
        assert bad is None,(name,'ZIP CRC/zlib failure',bad)
        c=f.read('result.csv')
    assert sha(c)==csha,(name,'result.csv SHA mismatch')
    (d/'result.csv').write_bytes(c)
print('restored and verified V9/V10 exact submission artifacts')
