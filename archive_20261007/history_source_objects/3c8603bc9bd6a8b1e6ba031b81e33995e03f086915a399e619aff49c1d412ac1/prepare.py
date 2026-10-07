"""Metadata-only preparation; root reviews and invokes the single freeze."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil,sys,importlib.util
import numpy as np
ROOT=Path(__file__).resolve().parent
OWN=('response.py','worker.py','prepare.py','controller.py','external_metric.py','protocol_test.py','PROPOSAL.json')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def require(v,m):
    if not v:raise ValueError(m)
def source_paths():
    p=read(ROOT/'PROPOSAL.json');return {**{n:ROOT/n for n in OWN},**{n:Path(p['canonical_source_snapshot'])/n for n in p['canonical_dependencies']}}
def source_manifest():return {n:sha(p) for n,p in source_paths().items()}
def validate_gates():
    p=read(ROOT/'PROPOSAL.json');t=read(ROOT/'TESTS.json');a=read(ROOT/'ACTUAL_FIT_RESPONSE_GATE.json');m=read(ROOT/'ROOT_MATH_REVIEW_FINAL.json');e=read(ROOT/'PROTOCOL_TESTS.json')
    require(t.get('passed') or t.get('status')=='passed','15 mathematical tests');require(a['passed'] and len(a['folds'])==3,'Actual three FIT block gate')
    require(m.get('passed') and m['mathematical_equations_accepted'] and m['source_reviewed_sha256']==sha(ROOT/'response.py'),'Root mathematical source gate')
    for n,h in m['gate_bindings'].items():require(sha(ROOT/n)==h,'Root accepted gate '+n)
    require(a['source_hashes']['response.py']==sha(ROOT/'response.py') and a['source_hashes']['test_response.py']==sha(ROOT/'test_response.py'),'Actual FIT response source')
    require(a['TESTS_sha256']==sha(ROOT/'TESTS.json') and not a['query_labels_read'] and a['optimizer_updates']==a['encoder_updates']==0,'No validation or optimization in actual gate')
    require(e['passed'] and e['source_hashes']==source_manifest() and e['optimizer_updates']==0 and not e['official_FIT_opened'] and not e['actual_query_truth_opened'],'Source-bound synthetic protocol gate')
    i=read(ROOT/'PREPARE_IMPORT_PROTOCOL_GATE.json');require(i['passed'] and i['source_hashes']==source_manifest() and i['actual_controls']==12 and not i['query_truth_opened'] and i['optimizer_updates']==0,'Fresh process explicit metric/helper import and12 actual control gate')
    require(p['optimizer_updates']==0 and not p['source_frozen'] and not p['actual_job_started'],'Original preparation scope')
    for n,h in p['canonical_dependencies'].items():require(sha(Path(p['canonical_source_snapshot'])/n)==h,'Exact canonical dependency '+n)
    for g,f in zip(p['geometries'],a['folds']):
        require(g['fold']==f['fold'] and g['encoder_step']==f['selected_step'],'Actual preselected geometry')
        for x,y in [('source_RESULT_sha256','source_RESULT_sha256'),('model_sha256','model_sha256'),('data_sha256','data_sha256'),('checkpoint_sha256','checkpoint_sha256')]:require(g[x]==f[y],'Actual FIT gate binds geometry '+x)
        require(f['constant_byteexact'] and f['baseparameter_unchanged'] and f['fixed_FIT_memory_and_keycache_unchanged'] and not f['query_labels_read'],'Actual zero-update constant and frozen state')
    return p,a
def augmented_controls(refs):
    out={}
    for kind,ref in refs.items():
        c=dict(ref);ss=Path(c['result']).parents[2]/'SESSION.json';c.update(source_session=str(ss),source_SESSION_sha256=sha(ss));out[kind]=c
    return out
def load_protocol_modules():
    p=read(ROOT/'PROPOSAL.json');canonical=Path(p['canonical_source_snapshot']).resolve()
    if str(canonical) not in sys.path:sys.path.append(str(canonical))
    import resource_gate
    require(Path(resource_gate.__file__).resolve()==canonical/'resource_gate.py' and sha(resource_gate.__file__)==p['canonical_dependencies']['resource_gate.py'],'Canonical immutable shared resource helper')
    spec=importlib.util.spec_from_file_location('fixed_response_local_metric_protocol',ROOT/'external_metric.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    require(Path(module.__file__).resolve()==ROOT/'external_metric.py','Explicit new local metric protocol import')
    return resource_gate,module
def import_gate():
    p=read(ROOT/'PROPOSAL.json');rg,module=load_protocol_modules();controls=[]
    for g in p['geometries']:
        require(sha(g['data'])==g['data_sha256'],'Blind packet bytes before role-only control protocol')
        with np.load(g['data'],allow_pickle=False) as z:ids=z['query_ids'].copy()
        refs=augmented_controls(p['historical_controls'][g['fold']]);module.validate_controls(refs,g['fold'],ids)
        controls.append(dict(fold=g['fold'],four_actual_control_roles_source_model_curves_prediction_hashes_exact=True))
    gate=dict(passed=True,metric_module=str(Path(module.__file__).resolve()),resource_module=str(Path(rg.__file__).resolve()),source_hashes=source_manifest(),actual_control_worlds=controls,actual_controls=12,actual_FIT_values_opened=False,query_truth_opened=False,optimizer_updates=0,production_snapshot_created=False,production_jobs_started=False)
    save(ROOT/'PREPARE_IMPORT_PROTOCOL_GATE.json',gate);return gate
def prepare():
    p,a=validate_gates();require(not any((ROOT/n).exists() for n in ('SESSION.json','snapshot','DRIVER.json','COMPLETED.json','STATE.json')),'One root-approved freeze only')
    rg,metric_protocol=load_protocol_modules();DEFAULT_STATES=rg.DEFAULT_STATES;validate_controls=metric_protocol.validate_controls
    plans={};controls={}
    # Metadata, lawful blind features/roles and historical predictions only. Never open label packets.
    for g in p['geometries']:
        require(sha(g['source_result'])==g['source_RESULT_sha256'],'Actual selected RESULT')
        for k,hk in [('model','model_sha256'),('checkpoint','checkpoint_sha256'),('prediction','prediction_sha256'),('data','data_sha256')]:require(sha(g[k])==g[hk],'Selected artifact '+k)
        z=np.load(g['data'],allow_pickle=False);require(set(z.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and not(set(z['fit_ids'])&set(z['query_ids'])),'Physical blind packet roles')
        require(np.isnan(z['fit_x'][:,23]).all() and np.isnan(z['query_x'][:,23]).all(),'Raw-Time ignores parent slot')
        c=augmented_controls(p['historical_controls'][g['fold']]);validate_controls(c,g['fold'],z['query_ids']);controls[g['fold']]=c
        for n,h in g['source_hashes'].items():require(sha(Path(g['source_snapshot'])/n)==h,'Historical immutable source '+n)
        tr=p['metric_truth_refs'][g['fold']];require(sha(tr['path'])==tr['sha256'],'Separate metric packet bytes; labels never opened')
    snapshot=ROOT/'snapshot';snapshot.mkdir()
    for n,path in source_paths().items():shutil.copyfile(path,snapshot/n)
    sources=source_manifest();require(all(sha(snapshot/n)==h for n,h in sources.items()),'Final copied sources exact')
    priority=[]
    for g,f in zip(p['geometries'],a['folds']):
        hist=g['historical_metrics'];strong=g['historical_actual_strong'];score=hist['score'];strong_score=strong['score'] if 'score' in strong else strong['metrics']['score']
        cost=f['local_block_seconds']*(g['fit_rows']+g['query_rows'])/f['block_rows']
        priority.append(dict(id='response_'+g['fold'],fold=g['fold'],geometry_RESULT_sha256=g['source_RESULT_sha256'],historical_score=score,historical_strong_score=strong_score,historical_minus_strong=score-strong_score,historical_minus_threefold_mean=g['historical_geometry_minus_threefold_mean'],measured_FIT_block_seconds=f['local_block_seconds'],estimated_response_only_seconds=cost,whole_job_cost_not_measured=True,new_decoder_gain_unknown=True))
    priority.sort(key=lambda q:(-q['historical_minus_strong'],-q['historical_minus_threefold_mean'],q['estimated_response_only_seconds'],q['fold']))
    pr=ROOT/'HISTORICAL_PRIORITY.json';save(pr,dict(scope='fixed_three_diagnostic_dispatch_only',records=priority,ACTUAL_FIT_RESPONSE_GATE_sha256=sha(ROOT/'ACTUAL_FIT_RESPONSE_GATE.json'),PROPOSAL_sha256=sha(ROOT/'PROPOSAL.json'),prior_real_owninner_only=True,new_decoder_scores_fabricated=False,all_three_may_start_together_no_policy_uplift=True))
    fields=('fold','encoder_step','source_result','source_RESULT_sha256','source_snapshot','source_hashes','model','model_sha256','checkpoint','checkpoint_sha256','prediction','prediction_sha256','data','data_sha256','config','parameter_sha256','preprocessing_sha256')
    state={}
    for g in p['geometries']:
        fold=g['fold'];jid='response_'+fold;data=ROOT/'blind_data'/(fold+'.npz');data.parent.mkdir(exist_ok=True);shutil.copyfile(g['data'],data)
        geometry={k:g[k] for k in fields};job=dict(id=jid,fold=fold,stage='inner',snapshot=str(snapshot),sources=sources,data=str(data),data_sha256=sha(data),geometry=geometry,out=str(ROOT/'results'/jid))
        jp=ROOT/'jobs'/(jid+'.json');save(jp,job);truth=p['metric_truth_refs'][fold]
        plans[fold]=dict(job=str(jp),job_sha256=sha(jp),metric_truth=truth['path'],metric_truth_sha256=truth['sha256'],controls=controls[fold])
        state[jid]=dict(id=jid,fold=fold,status='queued',job=str(jp),job_sha256=sha(jp))
    s=dict(schema='fixed_geometry_response_diagnostic_v1',scope='own_inner_only_fixed_geometry_response_diagnostic',run_dir=str(ROOT),snapshot=str(snapshot),sources=sources,plans=plans,priority_order=[q['id'] for q in priority],historical_priority_path=str(pr),historical_priority_sha256=sha(pr),deadline_utc='2026-10-03T03:00:00+00:00',max_workers=3,global_max_workers=14,cpu_percent_limit=92.,min_free_ram_gb=3.,resource_states=list(dict.fromkeys([str(x) for x in DEFAULT_STATES]+[str(Path(p['canonical_source_snapshot']).parent/'LIVE.json'),str(ROOT/'LIVE.json')])),encoder_optimizer_updates=0,response_optimizer_updates=0,PROPOSAL_sha256=sha(ROOT/'PROPOSAL.json'),engineering_gate_sha256=sha(ROOT/'PROTOCOL_TESTS.json'),math_gate_sha256=sha(ROOT/'ROOT_MATH_REVIEW_FINAL.json'),actual_FIT_gate_sha256=sha(ROOT/'ACTUAL_FIT_RESPONSE_GATE.json'),no_new_DreamRSI_policy=True,fixed_response=dict(ridge=.1,temperature=2,key_dim=64,modes=['constant','local_linear']))
    save(ROOT/'SESSION.json',s);save(ROOT/'STATE.json',dict(jobs=state,events=[],metric_process_started=False));save(ROOT/'READY.json',dict(passed=True,SESSION_sha256=sha(ROOT/'SESSION.json'),sources=sources,actual_jobs_launched=False,three_fixed_jobs=3,query_truth_opened=False,optimizer_updates=0));return s
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['check','import-check','prepare']);args=ap.parse_args()
    if args.action=='check':validate_gates();print('source protocol gates passed; not frozen')
    elif args.action=='import-check':import_gate();print('Fresh prepare import and12 control protocol gates passed; not frozen')
    else:prepare();print('three fixed diagnostic jobs prepared; not launched')
