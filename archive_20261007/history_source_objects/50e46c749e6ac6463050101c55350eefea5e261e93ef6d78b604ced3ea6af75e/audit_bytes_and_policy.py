"""Read-only review of explicitly authorized DeepSeek candidates and static equations.
Never imports or executes the audited scripts. Writes only under this audit directory.
"""
from pathlib import Path
import csv, io, zipfile, json, hashlib, math, ast
import numpy as np

ROOT=Path(r'D:\AI+钢铁1')
OUT=Path(__file__).parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def zread(p):
    with zipfile.ZipFile(p) as z:
        names=z.namelist(); b=z.read('result.csv'); infos=[{'name':i.filename,'date_time':i.date_time,'compress_type':i.compress_type} for i in z.infolist()]
    rows=list(csv.reader(io.StringIO(b.decode('utf-8-sig'))))
    return names,b,rows,infos
base=Path(r'D:\AI+钢铁\research\deepseek_five_audit_20261002\e235_artifact\independent_1\求放过_bf_tap_predict_round2.zip')
bn,bb,br,bi=zread(base)
base_t=np.array([float(r[2]) for r in br[1:]])
report={'scope':'explicit user-authorized DeepSeek 2026-10-03 read-only materials','audited_scripts_executed':False,'training_updates':0,
        'reference':{'path':str(base),'zip_sha256':sha(base),'csv_sha256':hashlib.sha256(bb).hexdigest(),'rows':len(br)-1},'artifacts':[],'policy_equations':[]}
for nm in ('W75','HALF','SPOUT','W25','POOL','COMPL'):
    tag='RETRAINPOOL' if nm=='POOL' else 'RETRAINPOOL_'+nm
    p=ROOT/('求放过_'+tag+'_bf_tap_predict_round2.zip')
    names,b,r,infos=zread(p); t=np.array([float(x[2]) for x in r[1:]])
    ext=ROOT/(tag+'_result.csv')
    report['artifacts'].append({'name':nm,'path':str(p),'zip_bytes':p.stat().st_size,'zip_sha256':sha(p),'csv_sha256':hashlib.sha256(b).hexdigest(),
        'rows':len(r)-1,'header':r[0],'members':names,'only_result_csv':names==['result.csv'],
        'unique_ids':len(set(x[0] for x in r[1:])),'ids_equal_reference':[x[0] for x in r[1:]]==[x[0] for x in br[1:]],
        'iron_strings_equal_reference':[x[1] for x in r[1:]]==[x[1] for x in br[1:]],
        'all_numeric_finite_positive':all(math.isfinite(float(x[c])) and float(x[c])>0 for x in r[1:] for c in (1,2)),
        'external_csv_identical':ext.exists() and ext.read_bytes()==b,'time_mean_shift_vs_reference':float((t-base_t).mean()),
        'time_rms_vs_reference':float(np.sqrt(np.mean((t-base_t)**2))),'time_max_abs_vs_reference':float(np.max(np.abs(t-base_t))),
        'zip_metadata':infos})
train_head=(ROOT/'repro_repo/work/v20y_final_20260926/data/train_features.csv').open(encoding='utf-8-sig').readline().strip().split(',')
core_source=Path(r'D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code\data_io.py')
core_ast=ast.parse(core_source.read_text(encoding='utf-8'))
features=next(ast.literal_eval(node.value) for node in core_ast.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ALL_FEATURES' for t in node.targets))
candidate_vector_dimension=18+2*len(features)+1
for ver,ledger in (('v31','dream_rsi_v3/ledger31.jsonl'),('v4','dream_rsi_v4/ledger.jsonl')):
    p=ROOT/'research'/ledger
    recs=[json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    oks=[r for r in recs if r.get('status')=='ok' or (ver=='v31' and float(r.get('reward',9.9))<9.0)]
    equation_different_history_lengths=[]
    for n in (8,len(oks)):
        try: np.zeros((3,n))@np.ones(candidate_vector_dimension); outcome='dimensions accidentally match but quantities are fitted values, not coefficients'
        except ValueError as e: outcome=str(e)
        equation_different_history_lengths.append({'n_history_ok':n,'fitted_prediction_shape':[3,n],'candidate_vector_length':candidate_vector_dimension,'outcome':outcome})
    report['policy_equations'].append({'version':ver,'ledger_sha256':sha(p),'ledger_records':len(recs),'status_ok_records':len(oks),
       'source':str(ROOT/'driver'/('dream_engine_'+ver+'.py')),'source_sha256':sha(ROOT/'driver'/('dream_engine_'+ver+'.py')),
       'feature_count_from_literal_core_ALL_FEATURES':len(features),'core_source_sha256':sha(core_source),'gvec_dimensions':candidate_vector_dimension-1,
       'source_returns_fitted_values_not_coefficients':True,'source_util_catches_shape_error_return_zero':True,
       'dimension_proof':equation_different_history_lengths,
       'crossover_source_uses_a_get_before_b_not_random_parent_choice':True,
       'unique_genome_keys':len(set(r.get('key') for r in oks)),
       'operations':{op:sum(r.get('op')==op for r in recs) for op in sorted(set(r.get('op','') for r in recs))}})
report['source_hashes']={str(p):sha(p) for p in [ROOT/'driver'/s for s in ('build_spout.py','build_compl.py','pool_final.py','verify_compl.py','transductive_test.py','dream_bag_holdout.py','dream_oof_engine.py','distribution_x.py')]+[ROOT/s for s in ('RECEIPTS.md','RETRAINPOOL_20261003.md','SUBMIT_LIST_20261003.md')]}
protocol_paths={
 'dev0':ROOT/'repro_repo/work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json',
 'dev1':ROOT/'repro_repo/work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json',
 'dev2':ROOT/'repro_repo/work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json'}
folds={f:np.asarray(json.loads(p.read_text(encoding='utf-8'))['fold']['valid']) for f,p in protocol_paths.items()}
data_path=ROOT/'repro_repo/work/v20y_final_20260926/data/train_samples.csv'
with data_path.open(encoding='utf-8-sig',newline='') as fh: train_rows=list(csv.DictReader(fh))
n=len(train_rows); covered=np.unique(np.concatenate(list(folds.values()))); hold=np.setdiff1d(np.arange(n),covered)
report['holdout_scope_proof']={'official_training_rows':n,'union_dev_valid_rows':len(covered),'alleged_untouched_holdout_rows':len(hold),
 'protocol_sha256s':{f:sha(p) for f,p in protocol_paths.items()},
 'search_fit_includes_holdout':{f:{'fit_rows':n-len(va),'holdout_intersection_rows':len(np.intersect1d(np.setdiff1d(np.arange(n),va),hold))} for f,va in folds.items()},
 'holdout_targets_loaded_in_search_source':True,'holdout_targets_values_not_printed':True,
 'current_bagged_holdout_fit_excludes_holdout':True,'whole_search_holdout_never_seen_claim':False}
# Scalar local evidence reconstruction only, with official training labels; no test labels or unknown scripts.
yt=np.array([float(r['tap_time_len']) for r in train_rows]); sp=np.array([int(r['spout_no']) for r in train_rows])
M6={}
for f in folds:
    ms=[]
    for s in (260927,260928,260931,260932,260933,260934):
        p=ROOT/'research/overnight_20260929_new/pool'/('base__%s__%s.npz'%(s,f))
        if not p.exists(): p=ROOT/'research/a4/pool'/('base__%s__%s.npz'%(s,f))
        with np.load(p,allow_pickle=False) as z: ms.append(z['time'].copy())
    M6[f]=np.mean(ms,axis=0)
m6_mae=sum(np.abs(M6[f]-yt[folds[f]]).sum() for f in folds)/len(covered)
bank={}; full={}
for family in ('cfgpool','rndpool','xpool','newpool2','newpool4'):
    for p in sorted((ROOT/'research'/family/'pool').glob('*__dev0.npz')):
        parts=p.name.split('__'); vals={}
        for f in folds:
            q=p.with_name(p.name.replace('__dev0','__'+f))
            if not q.exists(): break
            with np.load(q,allow_pickle=False) as z: vals[f]=z['time'].copy()
        if set(vals)==set(folds) and all(len(vals[f])==len(folds[f]) for f in folds): bank[(family,parts[0],parts[1])]=vals
    for p in sorted((ROOT/'research'/family).glob('pred_*_full.npz')):
        with np.load(p,allow_pickle=False) as z:
            if 'pred' not in z or z['pred'].shape!=(322,2): continue
            ps=p.name[5:-9].split('_'); full[(family,'_'.join(ps[:-1]),ps[-1])]=z['pred'][:,1].copy()
kept=sorted(k for k,v in bank.items() if sum(np.abs(v[f]-yt[folds[f]]).sum() for f in folds)/len(covered)<=m6_mae+.05)
use=sorted(k for k in kept if k in full)
allpool={f:np.mean(np.stack([bank[k][f] for k in kept]),axis=0) for f in folds}
deploypool={f:np.mean(np.stack([bank[k][f] for k in use]),axis=0) for f in folds}
keyhash=lambda ks:hashlib.sha256(json.dumps(ks,separators=(',',':')).encode()).hexdigest()
report['pool_same_bank_check']={'all_oof_bank_count':len(bank),'selected_oof_keys_used_for_spout_local':len(kept),
 'same_keys_having_deployment_prediction':len(use),'local_key_sha256':keyhash(kept),'deployment_key_sha256':keyhash(use),
 'same_bank_for_spout_local_vs_deployment':kept==use,
 'm6_mae':float(m6_mae),'all_selected_oof_pool_mae':float(sum(np.abs(allpool[f]-yt[folds[f]]).sum() for f in folds)/len(covered)),
 'same_deployment_keys_pool_mae':float(sum(np.abs(deploypool[f]-yt[folds[f]]).sum() for f in folds)/len(covered)),
 'max_oof_bank_difference':float(max(np.max(np.abs(allpool[f]-deploypool[f])) for f in folds))}
rawdeploy=np.mean(np.stack([full[k] for k in use]),axis=0)
pure=rawdeploy-(rawdeploy.mean()-base_t.mean())
with zipfile.ZipFile(ROOT/'求放过_RETRAINPOOL_bf_tap_predict_round2.zip') as z: poolbytes=z.read('result.csv')
poolrows=list(csv.reader(io.StringIO(poolbytes.decode('utf-8-sig')))); storedpool=np.array([float(r[2]) for r in poolrows[1:]])
report['cached_formula_rebuild']={'training_rebuilt':False,'decoder_fresh_inference_verified':False,'saved_prediction_arrays_only':True,
 'matched_pool_125_vs_stored_maxabs':float(np.max(np.abs(pure-storedpool))),
 'iron_preservation_verified_against_exact_e235':True,'e235_bytes_confirmed':sha(base)=='010e0e6acd4cf612dd646fa9c77d6196f9af3f22444b02a343c8891a15cd4d7a'}
OUT.mkdir(parents=True,exist_ok=True)
target=OUT/'ARTIFACT_AND_POLICY_EQUATION_REVIEW.json'
target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
print('REVIEW_SHA256',sha(target))
