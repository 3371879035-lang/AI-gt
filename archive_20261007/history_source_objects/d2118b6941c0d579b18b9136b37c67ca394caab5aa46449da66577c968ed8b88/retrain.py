"""Portable cold retraining from the official four CSVs and frozen code only."""
import argparse,shutil,subprocess,sys
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--workdir',type=Path,required=True);a=p.parse_args()
    source=Path(__file__).resolve().parent;work=a.workdir.resolve();data=a.data.resolve()
    if work==source or work.exists() and any(work.iterdir()):raise ValueError('Retraining requires a new empty directory')
    work.mkdir(parents=True,exist_ok=True)
    for f in source.glob('*.py'):shutil.copy2(f,work/f.name)
    shutil.copytree(source/'source',work/'source')
    shutil.copy2(source/'FROZEN_RECIPES.json',work/'FROZEN_RECIPES_TEMPLATE.json')
    def run(script,*args):subprocess.run([sys.executable,'-X','utf8','-B',str(work/script),*map(str,args)],cwd=work,check=True)
    run('prepare.py','--official-data',data,'--recipe-template',work/'FROZEN_RECIPES_TEMPLATE.json','--portable')
    run('test_preflight.py');run('runner.py','teachers');run('assemble_training.py');run('runner.py','heads');run('build_delivery.py')
    package=work/'delivery/TOP5_FULL_MODEL_ENGINEERING';out=work/'delivery/SUBMISSIONS'
    run('infer.py','--package',package,'--samples',data/'test_samples.csv','--features',data/'test_features.csv','--out',out)
    run('verify_delivery.py','--official-data',data)
    print('Full cold-training / model-only export / verification complete: '+str(work/'delivery'),flush=True)
if __name__=='__main__':main()
