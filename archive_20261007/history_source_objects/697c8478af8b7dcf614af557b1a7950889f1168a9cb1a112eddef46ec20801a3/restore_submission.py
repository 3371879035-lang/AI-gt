from pathlib import Path
import base64,hashlib,zipfile
HERE=Path(__file__).resolve().parent
b=base64.b64decode((HERE/'submission.zip.b64').read_text().strip());p=HERE/'submission.zip';p.write_bytes(b)
assert hashlib.sha256(b).hexdigest()=='0b334d8f26c43c3ed8f510c201cf62054a0c9c806994bea9e031e00e43f5e425'
with zipfile.ZipFile(p) as z:
 assert z.namelist()==['result.csv'] and z.testzip() is None
 result=z.read('result.csv');assert hashlib.sha256(result).hexdigest()=='bb2568caf1a960b38cb90aa82d39d5ed4118833d3a5b27918cdc65e04d926448'
 (HERE/'result.csv').write_bytes(result)
print({'zip_sha256':hashlib.sha256(b).hexdigest(),'csv_sha256':hashlib.sha256(result).hexdigest()})
