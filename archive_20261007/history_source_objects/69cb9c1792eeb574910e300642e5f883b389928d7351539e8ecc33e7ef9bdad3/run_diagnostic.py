"""One-time own-host diagnosis transport; no training or existing job restarts."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,subprocess
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
spec=importlib.util.spec_from_file_location('own_remote',REPO/'gpu_breakthrough_20261003/remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
REMOTE='/home/ubuntu/ai_gt_gpu_20261003/training_diagnostics_20261004_v1'
PY='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['gradients','deleted','collect']);a=ap.parse_args()
    if a.mode!='collect':
        receipt=ROOT/(a.mode+'_LOCAL_LAUNCH.json');assert not receipt.exists(),'Never repeat recorded action automatically'
        if a.mode=='gradients':
            remote.run(PY+' -','from pathlib import Path\np=Path('+repr(REMOTE)+')\nassert not p.exists()\np.mkdir()\n')
            remote.upload(ROOT/'gpu_diagnostics.py',REMOTE+'/gpu_diagnostics.py')
        else:
            remote.upload(ROOT/'deleted_fit.pt',REMOTE+'/deleted_fit.pt')
            remote.upload(ROOT/'DELETED_MANIFEST.json',REMOTE+'/DELETED_MANIFEST.json')
        recipe={'mode':a.mode,'source_sha256':sha(ROOT/'gpu_diagnostics.py'),'remote':REMOTE,'updates':0,'query_truth_read':False}
        receipt.write_text(json.dumps(recipe,indent=2),encoding='utf8')
        remote.run(PY+' -X utf8 -B '+REMOTE+'/gpu_diagnostics.py '+a.mode,timeout=120)
    code='from pathlib import Path\nimport json\np=Path('+repr(REMOTE)+')\nprint(json.dumps({f.name:json.loads(f.read_text()) for f in p.glob("*.json")}))'
    data=remote.run(PY+' -',code,60)
    result=json.loads(data)
    for name,value in result.items():(ROOT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'files':list(result),'completed':[k for k in result if k.endswith('_COMPLETED.json')]}))
if __name__=='__main__':main()
