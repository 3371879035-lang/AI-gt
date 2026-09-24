from __future__ import annotations
import argparse,sys,json,hashlib
from pathlib import Path
import joblib
HERE=Path(__file__).resolve().parent
V10=HERE.parent.parent/'parallel_rsi_v10_20260923'/'code'
sys.path.insert(0,str(V10));sys.path.insert(0,str(HERE))
from core import read_train,Anchor,SEEDS
from additive import AdditiveCandidate
from deploy import IRON35,IRON50,TIME
from v16_model import fit_extra

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data-dir',type=Path,required=True);ap.add_argument('--model-dir',type=Path,required=True);a=ap.parse_args()
 D=read_train(a.data_dir);anchor=Anchor(seeds=SEEDS,historical=False).fit(D)
 bundle={'anchor':anchor,'i35':AdditiveCandidate(IRON35,anchor).fit(D),'i50':AdditiveCandidate(IRON50,anchor).fit(D),'time':AdditiveCandidate(TIME,anchor).fit(D),'extra':fit_extra(D)}
 a.model_dir.mkdir(parents=True,exist_ok=True);p=a.model_dir/'pipeline.joblib';joblib.dump(bundle,p,compress=3)
 m={'version':'V16_pressure_cross_target_96.4618','pipeline_sha256':sha(p),'bytes':p.stat().st_size,'train_rows':len(D),'seeds':SEEDS}
 (a.model_dir/'manifest.json').write_text(json.dumps(m,indent=2));print(json.dumps(m))
if __name__=='__main__':main()
