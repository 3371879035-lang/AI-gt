"""Read-only supplemental frozen expert state checks for six actual C063 heads."""
from pathlib import Path
import os,json,hashlib,time,traceback,importlib.util
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parent/'matched_control'
OUT=ROOT/'independent_audit'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,z):Path(p).write_text(json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def require(v,s):
    if not v:raise AssertionError(s)
def main():
    import psutil
    p=psutil.Process(os.getpid())
    save(OUT/'SUPPLEMENTARY_AUDIT_DRIVER.json',dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline(),source=str(Path(__file__).resolve()),source_sha256=sha(__file__),started_epoch=time.time(),training_started=0))
    try:audit()
    except Exception:
        save(OUT/'SUPPLEMENTARY_AUDIT_FAILED.json',dict(traceback=traceback.format_exc(),training_started=0));raise
def audit():
    import numpy as np,torch
    torch.set_num_threads(1)
    session=read(ROOT/'SESSION.json');primary=read(OUT/'AUDIT_COMPLETED.json')
    require(primary['passed'] and primary['review_sha256']==sha(OUT/'AUDIT_REVIEW.json'),'Prior complete independent audit')
    source=Path(session['snapshot'])/'warm_channel_coupling_adapter.py'
    require(sha(source)==session['sources']['warm_channel_coupling_adapter.py'],'Frozen head source')
    spec=importlib.util.spec_from_file_location('_supplemental_c063_head',source);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    records=[]
    for fold in session['plans']:
        for stage in ('inner','outer'):
            job=read(ROOT/'jobs'/(fold+'_C063_seed261001_'+stage+'.json'));r=read(Path(job['out'])/'RESULT.json')
            require(sha(r['model_path'])==r['model_sha256'] and sha(job['warm_checkpoint'])==job['warm_checkpoint_sha256'],'Saved head/warm hashes')
            c=torch.load(job['warm_checkpoint'],map_location='cpu',weights_only=True)
            model=mod.WarmChannelCoupling.load(r['model_path']);stored=model.checkpoint
            require(c['seed']==stored['seed']==260975 and c['recipe']==stored['recipe'] and c['cols']==stored['cols']==[1],'Actual warm seed/recipe/target')
            for key in ('center','scale'):require(np.array_equal(c[key],stored[key]),'Frozen normalization '+key)
            require(set(c['state_dict'])==set(stored['state_dict'])==set(model.original.state_dict()),'Frozen original state schema')
            for key,tensor in c['state_dict'].items():
                require(np.array_equal(tensor.detach().numpy(),stored['state_dict'][key]),'Serialized original state exact '+key)
                require(torch.equal(tensor,model.original.state_dict()[key]),'Restored original tensor exact '+key)
            require(all(not p.requires_grad for p in model.original.parameters()),'Frozen original flags')
            require(all(torch.isfinite(p).all().item() for p in model.coupling.parameters()),'Finite learned coupling')
            require(model.epochs>0,'Actual nonzero checkpoint')
            records.append(dict(fold=fold,stage=stage,epochs=model.epochs,original_tensors=len(c['state_dict']),original_checkpoint_tensors_exact=True,original_normalization_exact=True,warm_seed=260975,model_sha256=r['model_sha256'],warm_sha256=job['warm_checkpoint_sha256']))
    review=dict(passed=True,training_started=0,primary_review_sha256=sha(OUT/'AUDIT_REVIEW.json'),source_sha256=sha(__file__),head_records=records,scope='All six selected frozen base expert states and reference normalization; no optimization replay.')
    save(OUT/'SUPPLEMENTARY_AUDIT_COMPLETED.json',review)
    print(json.dumps(dict(passed=True,heads=len(records),training_started=0)))
if __name__=='__main__':main()
