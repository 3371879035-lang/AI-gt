from pathlib import Path
import argparse,json,contextlib,io,base64,hashlib
import deploy as d
import nas_dispatch as n
ROOT=n.ROOT;REMOTE=n.REMOTE
SOURCE=ROOT/'continuation_source/continue_search.py'
SHA='ddd825c849a7769f3769240dc0b4707b5132b7f70c2eb4df2ed2ec92a0732b00'
SEG='search500_to2000_v1'
def stage(decision):
 assert d.sha(SOURCE)==SHA
 dp=ROOT/decision;actor=d.read(dp)
 choices=actor.get('continuations',[actor]);assert len(choices)==2
 d.remote.upload(SOURCE,REMOTE+'/continuation_source/continue_search.py')
 d.remote.upload(dp,REMOTE+'/'+decision)
 for arm in ['L','U']:
  row=next(v for v in choices if v['arm']==arm)
  assert row['action']=='CONTINUE_EXACT_STATE' and row['from_step']==500 and row['to_step']==2000
  report=d.read(ROOT/'remote_results/runs'/arm/'COMPLETED.json')
  point=next(v for v in report['evaluations'] if v['step']==500)
  assert row['parent_checkpoint']['sha256']==point['checkpoint']['sha256']
  op=f'continuation/{SEG}/{arm}';folder=ROOT/op;folder.mkdir(parents=True,exist_ok=True)
  cp=folder/'CONTRACT.json';assert not cp.exists()
  c={'schema':'NAS_search_continuation_contract_v1','arm':arm,'from_step':500,'to_step':2000,
   'checkpoints':row['checkpoints'],'wall_seconds':row['wall_seconds'],'controller_sha256':SHA,
   'deadline_utc':'2026-10-04T03:00:00+00:00','output_dir':op,
   'parent_freeze':{'path':'FREEZE.json','sha256':d.sha(ROOT/'FREEZE.json')},
   'parent_checkpoint':point['checkpoint'],
   'parent_audit':{'path':f'runs/{arm}/AUDIT_COMPLETED.json','sha256':d.sha(ROOT/'remote_results/runs'/arm/'AUDIT_COMPLETED.json')},
   'parent_completed':{'path':f'runs/{arm}/COMPLETED.json','sha256':d.sha(ROOT/'remote_results/runs'/arm/'COMPLETED.json')},
   'actor_decision':{'path':decision,'sha256':d.sha(dp)},'parent_source_sha256':d.read(ROOT/'FREEZE.json')['source_sha256'],
   'administrative_segment_not_learned_stop':True,'preserve_original_recipe_optimizer_and_RNG':True}
  d.write(cp,c)
  d.call('from pathlib import Path\np=Path('+repr(REMOTE+'/'+op)+')\np.mkdir(parents=True,exist_ok=True)\n')
  d.remote.upload(cp,REMOTE+'/'+op+'/CONTRACT.json')
 print(json.dumps({'staged':True,'segment':SEG,'training_started':False}))
def launch(mode,arm):
 cp=f'continuation/{SEG}/{arm}/CONTRACT.json';c=d.read(ROOT/cp)
 receipt=ROOT/'launches'/f'{SEG}_{arm}_{mode}.json';assert not receipt.exists()
 if mode=='train':
  n.admission_time()
  gatepath=ROOT/'remote_results'/c['output_dir']/'engineering/cuda/GATE.json';gate=d.read(gatepath)
  assert gate['pass'] and gate['contract_sha256']==d.sha(ROOT/cp) and gate['controller_sha256']==SHA
  ap=c['output_dir']+'/ADMISSION.json';assert not (ROOT/ap).exists()
  d.write(ROOT/ap,{'pass':True,'contract_sha256':d.sha(ROOT/cp),'controller_sha256':SHA,
   'decision_sha256':c['actor_decision']['sha256'],'gate_sha256':d.sha(gatepath),'scope':'Only1500 genuinely new updates after actual500'} )
  d.remote.upload(ROOT/ap,REMOTE+'/'+ap)
 args=[d.PY,'-X','utf8','-B',REMOTE+'/continuation_source/continue_search.py',mode,'--contract',cp,'--device','cuda']
 if mode=='train':args+=['--admission',ap]
 script='''from pathlib import Path
import subprocess,psutil,json,time
p=Path(REMOTE);rp=p/'launches'/NAME;assert not rp.exists()
log=open(p/(NAME+'.log'),'wb');ch=subprocess.Popen(ARGS,cwd=p,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);v=psutil.Process(ch.pid)
r={'mode':MODE,'arm':ARM,'run_id':RUN,'pid':v.pid,'created':v.create_time(),'exe':v.exe(),'cmdline':v.cmdline(),'time':time.time()}
rp.write_text(json.dumps(r,indent=2));print(json.dumps(r))
'''.replace('REMOTE',repr(REMOTE)).replace('NAME',repr(receipt.name)).replace('ARGS',repr(args)).replace('MODE',repr('continue_'+mode)).replace('ARM',repr(arm)).replace('RUN',repr(SEG+'_'+arm))
 receipt.write_bytes(d.call(script))
def metadata():
 script='''from pathlib import Path
import json,base64,hashlib
p=Path(REMOTE)/'continuation'/SEG;v={}
for f in p.rglob('*'):
 if f.is_file() and (f.suffix=='.json' or f.name=='EVENTS.jsonl'):
  b=f.read_bytes();v[f.relative_to(Path(REMOTE)).as_posix()]={'sha256':hashlib.sha256(b).hexdigest(),'base64':base64.b64encode(b).decode()}
print(json.dumps(v))
'''.replace('REMOTE',repr(REMOTE)).replace('SEG',repr(SEG))
 with contextlib.redirect_stdout(io.StringIO()):raw=d.call(script)
 values=json.loads(raw)
 for rel,v in values.items():
  b=base64.b64decode(v['base64']);assert hashlib.sha256(b).hexdigest()==v['sha256']
  p=ROOT/'remote_results'/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 print(json.dumps({'segment':SEG,'files':{k:d.read(ROOT/'remote_results'/k).get('pass',d.read(ROOT/'remote_results'/k).get('status')) for k in values if k.endswith('.json') and ('GATE' in k or 'COMPLETED' in k or 'FAILED' in k)}}))
p=argparse.ArgumentParser();p.add_argument('mode',choices=['stage','gate','train','audit','metadata']);p.add_argument('--decision');p.add_argument('--arm',choices=['L','U']);a=p.parse_args()
if a.mode=='stage':
 d.call('from pathlib import Path\nPath('+repr(REMOTE+'/continuation_source')+').mkdir(exist_ok=True)\n')
 stage(a.decision)
elif a.mode=='metadata':metadata()
else:launch(a.mode,a.arm)
