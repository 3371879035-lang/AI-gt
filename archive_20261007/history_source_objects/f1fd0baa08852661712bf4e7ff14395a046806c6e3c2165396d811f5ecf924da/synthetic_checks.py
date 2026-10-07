"""Synthetic actual500-to501 restore test, no official data/remote access."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import torch
import continue_search as wrapper
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'source'))
from state_tools import digest

def fixture():
    torch.manual_seed(846)
    x=torch.randn(8,22);x[:,21]=torch.arange(8)%2
    y=torch.stack([100+4*x[:,0],200+8*x[:,1]],1)
    fit={'raw22':x,'targets':y,'ids':['synthetic_%d'%i for i in range(8)],'feature_names':['f%d'%i for i in range(21)],'scope':'synthetic_only'}
    c={'arm':'L','to_step':501,'parent_freeze':{'sha256':'synthetic_engineering_only_not_a_scientific_freeze'}}
    parent={'scope':'synthetic_only','packet_sha256':{'FIT.pt':'synthetic_only'},'config':{'seed':742,'lr_W':.001,'lr_alpha':.0003,'batch_A':128,'batch_B':128,'clip_W':5.,'warmup_W_only':50,'max_updates':500,'wall_seconds':600}}
    return fit,c,parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume-input');ap.add_argument('--resume-output');a=ap.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    fit,c,parent=fixture();e=wrapper.make_engine(fit,c,parent,'cpu')
    if a.resume_input:
        state=torch.load(a.resume_input,map_location='cpu',weights_only=False);e.restore(state,500)
        event=e.update();result={'state':digest(e.computational_state()),'event':event}
        Path(a.resume_output).write_text(json.dumps(result,sort_keys=True),encoding='utf-8');return
    started=time.time()
    for _ in range(500):e.update()
    assert e.step==500 and e.counts['alpha_updates']==450 and e.counts['B_gradient_evaluations']==450
    snapshot=e.snapshot();event=e.update();expected={'state':digest(e.computational_state()),'event':event}
    # Temporary actual checkpoint; never write any scientific completion/admission.
    with tempfile.TemporaryDirectory(prefix='synthetic_resume_',dir=Path(__file__).parent) as tmp:
        tmp=Path(tmp).resolve();assert tmp.is_relative_to(Path(__file__).parent.resolve())
        p=tmp/'synthetic500.pt';out=tmp/'resumed.json';torch.save(snapshot,p)
        r=subprocess.run([sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),'--resume-input',str(p),'--resume-output',str(out)],capture_output=True,text=True,timeout=120)
        assert r.returncode==0,r.stderr
        assert json.loads(out.read_text(encoding='utf-8'))==expected
    report={'pass':True,'scope':'synthetic actual500updates plus uninterrupted501 versus independent freshprocess restore500to501; no official inputs or scientific run',
            'official_data_read':False,'query_data_read':False,'remote_operations':False,'scientific_admission_created':False,
            'actual_synthetic_from_step':500,'actual_synthetic_to_step':501,'model_both_Adam_all_RNG_AB_samplers_and_event_exact':True,
            'original_recipe_and_scope_binding_unchanged_across_restore':True,'wrapper_sha256':hashlib.sha256((Path(__file__).parent/'continue_search.py').read_bytes()).hexdigest(),
            'test_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'seconds':time.time()-started}
    (Path(__file__).parent/'SYNTHETIC_RESTORE_CHECKS.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))

if __name__=='__main__':main()
