import contextlib,hashlib,importlib.util,io,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
base=Path(__file__).resolve().parent
out=base/'transfer_fault_v1'
out.mkdir(exist_ok=False)
config=json.loads((base/'RUNTIME_CONFIG.json').read_text('utf-8-sig'))
run=Path(config['run_directory'])
snap19=run/'snapshots'/'00000019.json';snap20=run/'snapshots'/'00000020.json'
state=json.loads(snap20.read_text())['state']
rr=config['transport']['task_remote'];assert hashlib.sha256(Path(rr['path']).read_bytes()).hexdigest()==rr['sha256']
spec=importlib.util.spec_from_file_location('remote_transfer_diagnostic',rr['path']);remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
local_result=run/'mirror'/'outputs'/'repeat_f0_inner__marginal_tether'/'adaptation_000000_to_006000'/'RESULT.json'
ref=json.loads(local_result.read_text())['checkpoint_records'][-1]['FIT_decode']
destination=out/'diagnostic_saved_FIT_decode.npz'
result=subprocess.run(['scp',*remote.SSH_OPTIONS,remote.HOST+':'+ref['path'],str(destination)],capture_output=True,timeout=60,shell=False)
diag=dict(remote_reference=ref,diagnostic_destination=str(destination),returncode=result.returncode,stdout=result.stdout.decode('utf-8','replace'),stderr=result.stderr.decode('utf-8','replace'),download_exists=destination.exists())
if destination.exists():diag.update(download_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),expected_hash_exact=hashlib.sha256(destination.read_bytes()).hexdigest()==ref['sha256'])
items=[dict(chain_id=v['chain_id'],kind=v['kind'],identity=v['identity'],output_dir=v['output_dir']) for v in state['managed'].values()]
source='''import hashlib,json,psutil
from pathlib import Path
rows=[]
for item in '''+repr(items)+''':
 p=Path(item['output_dir']);r=p/'RESULT.json';failed=p/'FAILED.json';row={'chain_id':item['chain_id'],'failed_exists':failed.exists(),'result_exists':r.exists()}
 ident=item['identity']
 try:
  q=psutil.Process(ident['pid'])
  if q.create_time()!=ident['create_time']:row['identity_status']='PID_reused'
  elif q.exe()!=ident['executable'] or q.cmdline()!=ident['argv']:row['identity_status']='identity_mismatch'
  else:row.update(identity_status='own_identity_exact',alive=q.is_running() and q.status()!=psutil.STATUS_ZOMBIE)
 except psutil.NoSuchProcess:row.update(identity_status='confirmed_absent',alive=False)
 if r.exists():
  x=json.loads(r.read_text());row.update(result={'path':str(r),'sha256':hashlib.sha256(r.read_bytes()).hexdigest()},segment_updates=x['segment_updates'],source_hashes=x['source_hashes'],identity_bound_exact=x['identity']==ident)
 rows.append(row)
print(json.dumps(rows))
'''
capture=io.StringIO()
with contextlib.redirect_stdout(capture):raw=remote.run(config['transport']['remote_python']+' -X utf8 -B -',script=source,timeout=30)
rows=json.loads(raw.decode())
receipt=dict(schema='root_owned_transfer_fault_diagnostic_v1',at_utc=datetime.now(timezone.utc).isoformat(),original_snapshots={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (snap19,snap20)},transfer_probe=diag,owned_workers=rows,query_truth_reads=0,model_constructions=0,training_launches=0,optimizer_updates=0,automatic_retry=False,original_files_unchanged=True)
(out/'RECEIPT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=False))
