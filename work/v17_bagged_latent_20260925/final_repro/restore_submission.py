from pathlib import Path
import base64,hashlib,zipfile
HERE=Path(__file__).resolve().parent
b=base64.b64decode((HERE/'submission.zip.b64').read_text().strip())
p=HERE/'submission.zip';p.write_bytes(b)
h=hashlib.sha256(b).hexdigest();print({'bytes':len(b),'sha256':h})
assert h=='d3c79b5edb850adae3b90ada7c4f699008b081479462dfb25f887d1e36bdf864'
with zipfile.ZipFile(p) as z:
 assert z.namelist()==['result.csv'] and z.testzip() is None
 result=z.read('result.csv')
 assert hashlib.sha256(result).hexdigest()=='946000cbb96147aa4f14e02b5e02978ed8405ad9fd093d85ebd67ef8eeee6888'
 (HERE/'reference_result_v17.csv').write_bytes(result)
