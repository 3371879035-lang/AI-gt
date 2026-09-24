from __future__ import annotations
import argparse,sys,json,hashlib
from pathlib import Path
import joblib
HERE=Path(__file__).resolve().parent
WORK=HERE.parent.parent
V10=WORK/'parallel_rsi_v10_20260923'/'code'
V16=WORK/'v16_pressure_cross_target_20260924'/'final_repro'
sys.path.insert(0,str(V10));sys.path.insert(0,str(V16));sys.path.insert(0,str(HERE))
from core import read_train,Anchor,SEEDS
from additive import AdditiveCandidate
from deploy import IRON35,IRON50,TIME
from v16_model import fit_extra
from v17_model import fit_bagged,CONFIG

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data-dir',type=Path,required=True);ap.add_argument('--model-dir',type=Path,required=True);a=ap.parse_args()
 D=read_train(a.data_dir);anchor=Anchor(seeds=SEEDS,historical=False).fit(D)
 v16={'anchor':anchor,'i35':AdditiveCandidate(IRON35,anchor).fit(D),'i50':AdditiveCandidate(IRON50,anchor).fit(D),'time':AdditiveCandidate(TIME,anchor).fit(D),'extra':fit_extra(D)}
 bundle={'version':'V17_bagged_joint_latent_96.4662','v16':v16,'bagged':fit_bagged(D),'config':CONFIG}
 a.model_dir.mkdir(parents=True,exist_ok=True);p=a.model_dir/'pipeline.joblib'
 if p.exists():raise FileExistsError(p)
 joblib.dump(bundle,p,compress=3)
 m={'version':bundle['version'],'pipeline_sha256':sha(p),'bytes':p.stat().st_size,'train_rows':len(D),'seeds':SEEDS,'config':CONFIG}
 (a.model_dir/'manifest.json').write_text(json.dumps(m,indent=2));print(json.dumps(m))
if __name__=='__main__':main()
