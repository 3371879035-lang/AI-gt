import zipfile,hashlib
from pathlib import Path
a=Path(r'D:\AI+钢铁5\_repro_out.csv').read_bytes()
ref=zipfile.ZipFile(Path(r'D:\AI+钢铁1\求放过_E235xmed18130_bf_tap_predict_round2.zip')).read('result.csv')
print("assemble.py 复现      :",hashlib.sha256(a).hexdigest())
print("官方 96.5146 票 result:",hashlib.sha256(ref).hexdigest())
print("逐字节相同           :",a==ref)
print("kit/result.csv 相同   :",a==Path(r'D:\AI+钢铁1\REPRO_KIT_POOL141\result.csv').read_bytes())
