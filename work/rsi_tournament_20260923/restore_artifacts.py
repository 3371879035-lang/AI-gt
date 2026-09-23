from __future__ import annotations
from pathlib import Path
import base64, hashlib, zipfile

ROOT=Path(__file__).resolve().parent
ARTIFACTS={
    "V7A":{
        "b64":ROOT/"V7A"/"submission.zip.b64",
        "zip_sha256":"2195e118d5d2dd8b7ffcfb3cdb36a4d6e7cdeb0218aac4fc50365abf87a35654",
        "csv_sha256":"2988521bafa051c3b5dc7251916da3f8b102d4d99d635b442f5fa84a1a0601b9",
    },
    "V7B":{
        "b64":ROOT/"V7B"/"submission.zip.b64",
        "zip_sha256":"99779b818d13bc5a6d09b3f510151657a42860ddc3b33f8af4687bca81931f90",
        "csv_sha256":"4f73c1ebc7d49c4964ec0ca11e80307cd99efbb1c8f83746439507476d78563a",
    },
}
def sha(b:bytes)->str:return hashlib.sha256(b).hexdigest()
for name,a in ARTIFACTS.items():
    z=base64.b64decode(a["b64"].read_text().strip())
    assert sha(z)==a["zip_sha256"], (name,"zip hash mismatch")
    outdir=ROOT/name
    (outdir/"submission.zip").write_bytes(z)
    with zipfile.ZipFile(outdir/"submission.zip") as f:
        assert f.namelist()==["result.csv"]
        csv=f.read("result.csv")
    assert sha(csv)==a["csv_sha256"], (name,"csv hash mismatch")
    assert csv==(outdir/"result.csv").read_bytes(), (name,"repo result.csv differs")
print("V7A/V7B submission artifacts restored and verified.")
