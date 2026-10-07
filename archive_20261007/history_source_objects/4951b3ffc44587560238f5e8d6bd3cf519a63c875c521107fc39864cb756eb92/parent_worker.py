"""Prepare same-recipe parent predictions in an isolated process."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import hashlib
import json
from pathlib import Path
import time
from datetime import datetime,timezone
import parent_protocol


def main(job_path):
    j=json.loads(Path(job_path).read_text(encoding="utf-8"));root=Path(j["root"])
    for name,h in j["source_files"].items():
        assert hashlib.sha256((Path(j["source_dir"])/name).read_bytes()).hexdigest()==h
    settings=json.loads((root/"SETTINGS.json").read_text(encoding="utf-8"))
    assert datetime.now(timezone.utc)<datetime.fromisoformat(settings["stop_at"])
    started=time.monotonic()
    bundle=parent_protocol.get_parent_bundle(j["fold"],kind=j["parent_kind"],build=True,data_dir=root/"data")
    out=root/"artifacts"/j["job_id"];out.mkdir(parents=True,exist_ok=True)
    result={"status":"completed","job_id":j["job_id"],"fold":j["fold"],"kind":j["parent_kind"],
            "parent_identity":bundle["metadata"]["identity"],"parent_recipe_hash":bundle["metadata"]["parent_recipe_hash"],
            "wall_seconds":time.monotonic()-started}
    (out/"DONE.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--job",required=True);a=p.parse_args();main(a.job)
