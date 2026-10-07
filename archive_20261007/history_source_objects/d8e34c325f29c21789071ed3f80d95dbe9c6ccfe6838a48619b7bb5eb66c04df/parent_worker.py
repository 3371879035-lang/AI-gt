"""Own one immutable fold-local canonical parent repair job."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import argparse, hashlib, json, socket, time
from datetime import datetime, timezone
import canonical_parent as cp

def block(*args,**kwargs):
    raise RuntimeError("Network forbidden in canonical parent fit")

def main(path):
    job=json.loads(Path(path).read_text("utf-8"));root=Path(job["root"])
    for name,h in job["source_files"].items():
        assert hashlib.sha256((Path(job["source_dir"])/name).read_bytes()).hexdigest()==h
    settings=json.loads((root/"SETTINGS.json").read_text("utf-8"))
    assert datetime.now(timezone.utc)<datetime.fromisoformat(settings["stop_at"])
    socket.socket.connect=block;socket.socket.connect_ex=block;socket.create_connection=block
    started=time.monotonic()
    bundle=cp.get_parent_bundle(job["fold"],build=True,data_dir=root/"data")
    result={"status":"completed","job_id":job["job_id"],"fold":job["fold"],"kind":cp.KIND,
        "parent_identity":bundle["metadata"]["identity"],"parent_recipe_hash":bundle["metadata"]["parent_recipe_hash"],
        "wall_seconds":time.monotonic()-started,"claims_scope":"Canonical fixed-epoch T2 parent protocol repair only; no new candidate, official score or independent holdout claim"}
    out=root/"artifacts"/job["job_id"];out.mkdir(parents=True,exist_ok=True)
    (out/"DONE.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--job",required=True);main(p.parse_args().job)
