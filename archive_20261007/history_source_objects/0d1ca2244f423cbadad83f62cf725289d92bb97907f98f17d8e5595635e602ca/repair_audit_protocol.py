"""Fix a report-byte binding protocol, preserving the failed audit and models."""
import json
import subprocess
import hashlib
from pathlib import Path
from driver import ROOT,RROOT,PY,remote,transfer,write,sha

def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def main():
    assert (ROOT/'COMPLETED.json').exists() and (ROOT/'AUDIT_FAILED.json').exists()
    assert not (ROOT/'AUDIT_V2_LAUNCH.json').exists()
    identity=json.loads((ROOT/'AUDIT_DRIVER.remote.json').read_text())
    check=remote(f'''import psutil,json
d={identity!r}
try:
 p=psutil.Process(d['pid']); alive=p.create_time()==d['created'] and p.exe()==d['exe'] and p.cmdline()==d['cmdline']
except psutil.Error: alive=False
print(json.dumps(dict(recorded_audit_alive=alive)))
''');assert not check['recorded_audit_alive']
    previous=json.loads((ROOT/'AUDIT_PLAN.json').read_text())
    paths={v['out']:v['result_sha256'] for v in previous['segments']}
    observed=remote(f'''import json,pathlib,hashlib
out={{}}
for p in {list(paths)!r}:
 f=pathlib.Path(p)/'RESULT.json';b=f.read_bytes()
 out[p]={{'raw_sha256':hashlib.sha256(b).hexdigest(),'LF_sha256':hashlib.sha256(b.replace(b'\\r\\n',b'\\n')).hexdigest(),'value':json.loads(b)}}
print(json.dumps(out))
''')
    bindings=[];segments=[]
    for folder,item in observed.items():
        local=ROOT/'results'/Path(folder).name/'RESULT.json';raw=local.read_bytes()
        value=json.loads(raw)
        assert value==item['value'],'Report values differ; do not bypass binding'
        lf=hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()
        assert lf==item['LF_sha256'],'Not just newline representation'
        bindings.append(dict(id=value['id'],local_raw_sha256=sha(local),remote_raw_sha256=item['raw_sha256'],
            LF_sha256=lf,parsed_report_exact=True))
        segments.append(dict(out=folder,result_sha256=item['raw_sha256'],canonical_RESULT_sha256=canonical(value)))
    source=(ROOT/'audit_saved_gpu.py').read_text()
    source=source.replace("out=ROOT/'audit'","out=ROOT/'audit_v2'")
    source=source.replace("assert sha(folder/'RESULT.json')==item['result_sha256']", "assert sha(folder/'RESULT.json')==item['result_sha256']\n            assert hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()==item['canonical_RESULT_sha256']")
    audit=ROOT/'audit_saved_gpu_v2.py';audit.write_text(source,encoding='utf-8')
    plan=dict(source_hashes=previous['source_hashes'],segments=segments,query_truth_physically_absent=True)
    write(ROOT/'AUDIT_PLAN_V2.json',plan)
    repair=dict(failure_type='Local Windows reserialized RESULT JSON uses CRLF while original remote bytes use LF',
        reports_parsed_exact=True,raw_remote_and_local_hashes_preserved=bindings,
        model_prediction_or_freeze_changed=False,training_repeated=False,old_audit_preserved=True,
        replacement_audit_source_sha256=sha(audit),new_plan_sha256=sha(ROOT/'AUDIT_PLAN_V2.json'))
    write(ROOT/'AUDIT_PROTOCOL_REPAIR.json',repair)
    transfer(audit,RROOT+'/audit_saved_gpu_v2.py');transfer(ROOT/'AUDIT_PLAN_V2.json',RROOT+'/AUDIT_PLAN_V2.json')
    launched=remote(f'''import subprocess,json,pathlib
root=pathlib.Path({RROOT!r})
if (root/'audit_v2/AUDIT_DRIVER.json').exists():raise RuntimeError('No duplicate audit')
log=open(root/'audit_v2.log','ab')
p=subprocess.Popen([{PY!r},'-B',str(root/'audit_saved_gpu_v2.py'),'--plan',str(root/'AUDIT_PLAN_V2.json')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
print(json.dumps(dict(pid=p.pid)))
''')
    write(ROOT/'AUDIT_V2_LAUNCH.json',dict(**launched,source_sha256=sha(audit)))
    print(dict(audit_started=True,training_repeated=False,report_count=len(bindings),all_report_values_exact=True))
if __name__=='__main__':main()
