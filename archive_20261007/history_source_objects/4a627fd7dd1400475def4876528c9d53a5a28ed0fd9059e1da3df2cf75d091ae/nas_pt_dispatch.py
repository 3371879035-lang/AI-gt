from pathlib import Path
import argparse,json
import deploy as d
ROOT=d.ROOT/'architecture_learning';REMOTE=d.REMOTE+'/architecture_learning'
SOURCE=ROOT/'research_actor/pt_stability_probe.py'
EXPECTED='2a3bf206d7f59a7650301b6915caf6e2010fee72279593e4645643335e191ca2'
assert d.sha(SOURCE)==EXPECTED
p=argparse.ArgumentParser();p.add_argument('--arm',required=True,choices=['L','U']);a=p.parse_args()
receipt=ROOT/'launches'/f'{a.arm}_pt_stability.json';assert not receipt.exists()
admission=ROOT/'research_actor/PT_STABILITY_ADMISSION.json'
if not admission.exists():
 d.write(admission,{'pass':True,'freeze_sha256':d.sha(ROOT/'FREEZE.json'),'probe_source_sha256':EXPECTED,'arms':['L','U'],'checkpoints':[50,100,200,350,500],'scope':'Read-only audited FIT A/B graph extraction diagnostics, no optimizer updates or query'})
d.call('from pathlib import Path\np=Path('+repr(REMOTE+'/research_actor')+')\np.mkdir(exist_ok=True)\n')
d.remote.upload(SOURCE,REMOTE+'/research_actor/'+SOURCE.name)
d.remote.upload(admission,REMOTE+'/research_actor/'+admission.name)
args=[d.PY,'-X','utf8','-B',REMOTE+'/research_actor/'+SOURCE.name,'--arm',a.arm,'--admission','research_actor/'+admission.name]
code='''from pathlib import Path
import subprocess,psutil,json,time,hashlib
p=Path(REMOTE);rp=p/'launches'/NAME;assert not rp.exists()
assert hashlib.sha256((p/'research_actor/pt_stability_probe.py').read_bytes()).hexdigest()==HASH
audit=json.loads((p/'runs'/ARM/'AUDIT_COMPLETED.json').read_text());assert audit['pass'] and audit['freeze_sha256']==FREEZE
log=open(p/(NAME+'.log'),'wb')
c=subprocess.Popen(ARGS,cwd=p,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);v=psutil.Process(c.pid)
r={'mode':'pt_stability','arm':ARM,'run_id':ARM+'_pt_stability','pid':v.pid,'created':v.create_time(),'exe':v.exe(),'cmdline':v.cmdline(),'time':time.time(),'source_sha256':HASH}
rp.write_text(json.dumps(r,indent=2));print(json.dumps(r))
'''.replace('REMOTE',repr(REMOTE)).replace('NAME',repr(receipt.name)).replace('ARGS',repr(args)).replace('ARM',repr(a.arm)).replace('HASH',repr(EXPECTED)).replace('FREEZE',repr(d.sha(ROOT/'FREEZE.json')))
receipt.write_bytes(d.call(code))
