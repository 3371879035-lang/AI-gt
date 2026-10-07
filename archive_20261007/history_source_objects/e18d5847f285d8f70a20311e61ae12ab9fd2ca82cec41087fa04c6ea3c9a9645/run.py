"""Offline T2 model inference / fixed-recipe full retraining entry point."""
from pathlib import Path
import argparse,json,subprocess,sys,zipfile,hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed
from runtime import ROOT,SEEDS,predict_frame,read_frame,write_result,seal_models

def train(data,models,workers):
    if models.exists():raise FileExistsError('Refusing to overwrite existing trained model directory')
    models.mkdir(parents=True)
    commands=[
      ['restore_upstream.py','--data',str(data),'--cold-v20','--model-dir',str(models)],
      ['restore_all_experts.py','--data',str(data),'--workers',str(workers),'--model-dir',str(models),'--seeds',*[str(s) for s in SEEDS]],
      ['restore_expert.py','--data',str(data),'--seed','260927','--upstream-product','--model-dir',str(models)],
    ]
    def fit(command):
        script,*args=command
        subprocess.run([sys.executable,'-X','utf8','-B',str(ROOT/script),*args],check=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(fit,command) for command in commands]
        for f in as_completed(futures):f.result()
    seal_models(models)
    return {'training_completed':True,'model_dir':str(models),'training_test_files_used':False,'epochs':'Original archived training decisions; fixed, not reselected using test output'}

def predict(data,models,out,make_zip):
    if out.exists():raise FileExistsError('Refusing to overwrite output')
    frame=read_frame(data,'test');p=predict_frame(frame,models=models);digest=write_result(out,frame.sample_id,p)
    report={'rows':len(frame),'result_sha256':digest,'model_inference':True,'cached_test_predictions_used':False,'test_labels_used':False,'output':str(out)}
    if make_zip:
        zpath=out.with_suffix('.zip')
        if zpath.exists():raise FileExistsError(str(zpath))
        with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED) as z:z.write(out,'result.csv')
        with zipfile.ZipFile(zpath) as z:
            if z.namelist()!=['result.csv'] or z.read('result.csv')!=out.read_bytes():raise ValueError('ZIP format')
        report['result_zip']=str(zpath)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('predict');p.add_argument('--data-dir',type=Path,default=ROOT/'data');p.add_argument('--model-dir',type=Path,default=ROOT/'models');p.add_argument('--out',type=Path,default=ROOT/'output/result.csv');p.add_argument('--zip',action='store_true')
    t=sub.add_parser('train');t.add_argument('--data-dir',type=Path,default=ROOT/'data');t.add_argument('--model-dir',type=Path,required=True);t.add_argument('--workers',type=int,default=3)
    a=parser.parse_args();report=train(a.data_dir,a.model_dir,a.workers) if a.mode=='train' else predict(a.data_dir,a.model_dir,a.out,a.zip)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
