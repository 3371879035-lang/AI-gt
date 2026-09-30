import hashlib
from pathlib import Path
import predict, subprocess, sys
H=Path(__file__).resolve().parent
submitted=(H/'result.csv').read_bytes()
p=predict.main(H/'result_check.csv')
got=p.read_bytes()
print('submitted result.csv :', hashlib.sha256(submitted).hexdigest())
print('reproduced result.csv:', hashlib.sha256(got).hexdigest())
print('BYTE-IDENTICAL:', submitted==got)
sys.exit(0 if submitted==got else 1)
