from pathlib import Path
import json,hashlib,os,psutil
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[1]/'profiled_cp'
ROOT=HERE.parents[3]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    busy=psutil.cpu_percent(interval=1.)
    gate=dict(available_GiB=psutil.virtual_memory().available/2**30,estimated_spare_cpu=os.cpu_count()*(1-busy/100),check_count=1)
    gate['passed']=gate['available_GiB']>=5.9 and gate['estimated_spare_cpu']>=2
    evidence=[]
    for name in ('profiled_cp_lad.py','bounded_lad.py','tensor_anova.py','model_common.py'):
        p=SOURCE/name; b=p.read_bytes(); (HERE/name).write_bytes(b)
        evidence.append(dict(source=str(p),copy=str(HERE/name),sha256=sha(p)))
    for p in (ROOT/'results').glob('CPJ*.json'):
        r=json.loads(p.read_text('utf-8')); assert r['status']=='completed'
        curves=Path(r['curves_path']); c=json.loads(curves.read_text('utf-8'))
        evidence.append(dict(result=str(p),sha256=sha(p),curves=str(curves),curves_sha256=sha(curves),source_hash=r['source_hash'],selected_settings=r['selected_settings'],curve_stages=list(c)))
    (HERE/'SOURCE_BINDINGS.json').write_text(json.dumps(dict(resource_gate=gate,evidence=evidence,real_labels_read=False,model_loaded=False),indent=2),encoding='utf-8')
    print(json.dumps(gate))
if __name__=='__main__':main()
