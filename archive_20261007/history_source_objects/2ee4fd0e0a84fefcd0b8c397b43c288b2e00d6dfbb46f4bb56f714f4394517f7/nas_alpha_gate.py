from pathlib import Path
import json, time
import deploy as d

ROOT=d.ROOT/'architecture_learning'
REMOTE=d.REMOTE+'/architecture_learning'
EXPECTED='0b40d990c4d86357f269b52c42f2cf58948d892b28799a3ac78cf8f32e4321cf'
p=ROOT/'engineering_scripts/check_cuda_alpha_resume.py'
assert d.sha(p)==EXPECTED
receipt=ROOT/'launches/cuda_alpha_gate.json'
assert not receipt.exists(), 'single-use engineering launch'
d.call('from pathlib import Path\np=Path('+repr(REMOTE+'/engineering_scripts')+')\np.mkdir(exist_ok=True)\n')
d.remote.upload(p,REMOTE+'/engineering_scripts/'+p.name)
args=[d.PY,'-X','utf8','-B',REMOTE+'/engineering_scripts/'+p.name,'check','--expected-self-sha256',EXPECTED]
code='''from pathlib import Path
import subprocess,psutil,json,time,hashlib
p=Path(REMOTE)
assert hashlib.sha256((p/'engineering_scripts/check_cuda_alpha_resume.py').read_bytes()).hexdigest()==HASH
rp=p/'launches/cuda_alpha_gate.json';assert not rp.exists()
log=open(p/'cuda_alpha_gate.log','wb')
c=subprocess.Popen(ARGS,cwd=p,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
v=psutil.Process(c.pid)
r={'mode':'cuda_alpha_gate','arm':'L','run_id':'cuda_alpha','pid':v.pid,'created':v.create_time(),'exe':v.exe(),'cmdline':v.cmdline(),'time':time.time(),'source_sha256':HASH}
rp.write_text(json.dumps(r,indent=2));print(json.dumps(r))
'''.replace('REMOTE',repr(REMOTE)).replace('HASH',repr(EXPECTED)).replace('ARGS',repr(args))
receipt.write_bytes(d.call(code))
print(receipt.read_text())
