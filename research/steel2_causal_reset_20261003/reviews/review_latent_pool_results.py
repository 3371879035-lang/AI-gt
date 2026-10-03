"""Root read of every persisted curve and numerical cold receipt; no fitting."""
from pathlib import Path
import json,hashlib,datetime,math
R=Path(__file__).resolve().parents[1];H=R/'model_dream/frozen_latent_pool_4625761bb856/adapter'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
arms={}; allbindings={};selection={};inits=[];orders=[]
for a in ('decode_then_pool','pool_then_decode'):
    d=H/'PRIVATE'/a; curves=read(d/'CURVES.json');diags=read(d/'DIAGNOSTICS.json');fit=read(d/'FIT_COMPLETE.json');report=read(d/'REPORT.json')
    if report['status']!='COMPLETE_AFTER_ZERO_FIT_COLD_RESUME' or report['new_fit_calls']!=0:raise RuntimeError('Actual cold still pending')
    for stage in ('selection','refit'):
        receipt=read(d/(stage+'_PERSISTED.json'))
        for rel,h in receipt['file_sha256'].items():
            if sha(d/rel)!=h:raise RuntimeError('Persisted source/state drift')
        for row in curves[stage]:
            if row['fit_floor_count']!=0 or not math.isfinite(row['fit_time_mae_min']):raise RuntimeError('Actual finite/floor evidence')
    selected=int(fit['selected_settings']['epochs']);q=curves['selection'];selection[a]=q
    best=min(q,key=lambda z:z['selection_time_mae_min'])
    if best['epoch']!=selected:raise RuntimeError('Selected actual curve mismatch')
    for label,cold in report['cold'].items():
        if not cold['same_order_same_cold_exact'] or not cold['same_order_fresh_cold_exact'] or cold['row_reorder_maxabs']>cold['row_reorder_atol']:raise RuntimeError('Cold numerical mismatch')
        receipts=list((d/(label+'_COLD_ATTEMPTS')).glob('*/RECEIPT.json'))
        if not receipts:raise RuntimeError('Fresh reload receipt missing')
        for p in receipts:
            z=read(p)
            if z.get('model_sha256')!=sha(d/(label+'.pt')) or z.get('input_sha256')!=sha(d/(label+'_INPUT.npz')) or z.get('output_sha256')!=sha(p.parent/'FRESH.npy') or z.get('new_fit_calls')!=0:raise RuntimeError('Cold receipt hash mismatch')
    probes={s:read(d/(s+'_FIXED_PROBE.json')) for s in ('selection','refit')}
    arms[a]=dict(selected_epoch=selected,selection_epochs=q[-1]['epoch'],refit_epochs=curves['refit'][-1]['epoch'],
        optimizer_updates=fit['optimizer_updates'],actual_passes=fit['actual_passes'],
        parent_inner_mae_min=q[0]['selection_time_mae_min'],selected_inner_mae_min=best['selection_time_mae_min'],
        inner_mae_change_vs_parent_min=best['selection_time_mae_min']-q[0]['selection_time_mae_min'],
        selection_fit_at_best_min=best['fit_time_mae_min'],selection_terminal_fit_min=q[-1]['fit_time_mae_min'],
        selection_terminal_inner_min=q[-1]['selection_time_mae_min'],refit_fit_initial_min=curves['refit'][0]['fit_time_mae_min'],refit_fit_terminal_min=curves['refit'][-1]['fit_time_mae_min'],
        branch_gradient_max=diags['selection']['branch_gradient_max'],selected_fixed_probe=probes['selection']['selected'],
        refit_fixed_probe=probes['refit']['refit'],cold=report['cold'],
        convergence_proved=False,outer_scored=False,official_gain=False)
    inits.append(fit['initial_parameter_sha256']);orders.append(fit['permutation_hashes'])
    for p in [d/'CURVES.json',d/'DIAGNOSTICS.json',d/'FIT_COMPLETE.json',d/'REPORT.json',d/'FAILURE.json',d/'selection_FIXED_PROBE.json',d/'refit_FIXED_PROBE.json']:
        allbindings[str(p.relative_to(R)).replace('\\','/')]=sha(p)
if len(set(inits))!=1 or orders[0][:min(map(len,orders))]!=orders[1][:min(map(len,orders))]:raise RuntimeError('Common initialized parameters/prefix mismatch')
c=selection['decode_then_pool'];t=selection['pool_then_decode'];n=min(len(c),len(t))
prefix=[dict(epoch=c[i]['epoch'],treatment_minus_control_fit_min=t[i]['fit_time_mae_min']-c[i]['fit_time_mae_min'],
             treatment_minus_control_inner_min=t[i]['selection_time_mae_min']-c[i]['selection_time_mae_min']) for i in range(n)]
v=dict(status='ROOT_REVIEWED_COMPLETE_SINGLE_DEV0_INTERNAL_PAIR_NO_OUTER_GAIN',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 family='MODEL_DREAM_RAW_LABEL_LATENT_AGGREGATION_ORDER',problem_id='P2',complete_internal_pair=True,
 actual_fit_calls=4,zero_fit_cold_recovery_calls=2,total_actual_passes=sum(x['actual_passes'] for x in arms.values()),
 total_optimizer_updates=sum(x['optimizer_updates'] for x in arms.values()),initialization_and_shuffle_prefix_same=True,
 arms=arms,common_prefix_epoch_comparison=prefix,all_evidence_sha256=allbindings,
 direct_findings=['Both real selected early checkpoints lower this reused inner Time MAE than original parent; no outer or official verification',
 'Selected prediction reacts to context/label and aggregation-order perturbations on fixed eight fit-X probes; not evidence of causal accuracy contribution',
 'Both later trajectories substantially lower fit MAE while worsening internal MAE; simply extending clock would select inferior checkpoints',
 'Treatment versus control changes sign along common prefix; selected-best difference also changes epoch, so no universal aggregation-order winner',
 'Both stages persisted before JSON cold-report failure; separate zero-fit serialization recovery preserved old source/models/FAILURE'],
 next_research='Complete true feedback to autonomous proposer; isolate parent-world residual transport and useful contextual signal before deeper learning. Do not seed/lr/clock-sweep fixed recipe.',
 statistical_limits=['One reused dev0, selected checkpoints, no independent unseen holdout',
 'Affine label embedding treatment retains weighted first moment; old joint-PC postpool already covered',
 'Query bypass and fit-only label reversal are reliance probes, not literal whole-pipeline LOO or accuracy experiment',
 'OOF parent size/member/prep/calibration change jointly; no sole root cause established'],
 candidate_created=False,new_official_score=None,outer_scored=False,policy_reward_emitted=False)
path=R/'reviews/LATENT_POOL_ROOT_ENGINEERING_RESULT_REVIEW.json';put(path,v)
ledgerpath=R/'model_execution/ENGINEERING_REVIEW_LEDGER.json';ledger=read(ledgerpath)
event=dict(event_id='MODEL_LATENT_POOL_COMPLETE_INTERNAL_PAIR',family=v['family'],problem_id='P2',family_complete=True,complete_internal_pair=True,
 metric_scope='one_reused_dev0_internal_selection_ownrefit_engineering',root_review_sha256=sha(path),policy_reward_emitted=False,outer_scored=False,time=v['time'])
ledger=[x for x in ledger if x.get('event_id')!=event['event_id']]+[event];put(ledgerpath,ledger)
print(json.dumps(dict(status=v['status'],passes=v['total_actual_passes'],updates=v['total_optimizer_updates'],
 inner={a:[x['parent_inner_mae_min'],x['selected_inner_mae_min']] for a,x in arms.items()},new_official_gain=False)))
