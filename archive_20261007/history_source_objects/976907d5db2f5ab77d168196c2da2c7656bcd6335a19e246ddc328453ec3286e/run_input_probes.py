from pathlib import Path
import csv, hashlib, json, os, shutil, subprocess, sys, time
import numpy as np
A=Path(__file__).resolve().parent
P=json.loads((A/'paths.json').read_text('utf-8')); C=Path(P['package'])/'AIC-2026-53177580-代码工程';D=A/'data'
env=os.environ.copy();env.update(PYTHONIOENCODING='utf-8',PYTHONUTF8='1',PYTHONNOUSERSITE='1',PYTHONPATH=str(A/'guard'),COLD_AUDIT_ROOT=str(A),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
def execute(name, args):
    argv=[sys.executable,'-X','utf8','-B',*map(str,args)];start=time.time()
    with (A/'logs'/f'{name}.log').open('w',encoding='utf-8') as f:r=subprocess.run(argv,cwd=C,env=env,stdout=f,stderr=subprocess.STDOUT)
    return {'argv':argv,'returncode':r.returncode,'seconds':round(time.time()-start,2),'log':str(A/'logs'/f'{name}.log')}
def readcsv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:reader=csv.DictReader(f);return reader.fieldnames,list(reader)
def writecsv(path,fields,items):
    with path.open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(items)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert not (A/'frozen_inference_repeat').exists()
repeat=execute('frozen_repeat',[C/'reproduce_end_to_end.py','--data-dir',D,'--mode','frozen','--work',A/'frozen_inference_repeat'])
assert repeat['returncode']==0
repeat['identical']=sha(A/'frozen_inference_repeat/result.csv')==sha(A/'frozen_inference/result.csv')
assert repeat['identical']
changed=A/'probe_changed_features';label=A/'probe_forbidden_labels'
for directory in (changed,label):
    directory.mkdir(exist_ok=False)
    for name in ['train_samples.csv','train_features.csv','test_samples.csv','test_features.csv']:shutil.copyfile(D/name,directory/name)
fields,items=readcsv(changed/'test_features.csv');old=items[0]['air_volume'];items[0]['air_volume']=str(float(old)*1.1+1)
writecsv(changed/'test_features.csv',fields,items)
feature=execute('input_feature_perturb',[C/'e235_warm_expert/run_requested_e235.py','--kit',C/'e235_warm_expert','--data',changed,'--out',A/'probe_feature_output'])
assert feature['returncode']==0
_,original=readcsv(A/'frozen_inference/e235/result.csv');_,new=readcsv(A/'probe_feature_output/result.csv')
oa=np.array([[float(x['pred_tap_iron']),float(x['pred_tap_time_len'])] for x in original]);na=np.array([[float(x['pred_tap_iron']),float(x['pred_tap_time_len'])] for x in new])
feature.update(changed_feature='air_volume',changed_sample_id=items[0]['sample_id'],original_value=old,new_value=items[0]['air_volume'],output_changed=not np.array_equal(oa,na),max_abs_diff=float(abs(oa-na).max()))
assert feature['output_changed']
fields,items=readcsv(label/'test_samples.csv');fields+=['tap_iron','tap_time_len']
for item in items:item.update(tap_iron='999',tap_time_len='999')
writecsv(label/'test_samples.csv',fields,items)
targets=execute('forbidden_test_targets',[C/'e235_warm_expert/run_requested_e235.py','--kit',C/'e235_warm_expert','--data',label,'--out',A/'probe_forbidden_output'])
targets['rejected_for_correct_reason']='Test target fields forbidden' in Path(targets['log']).read_text('utf-8')
assert targets['returncode']!=0 and targets['rejected_for_correct_reason']
result={'repeat_in_fresh_process':repeat,'feature_response':feature,'test_target_rejection':targets}
(A/'evidence/INPUT_PROBES.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))
