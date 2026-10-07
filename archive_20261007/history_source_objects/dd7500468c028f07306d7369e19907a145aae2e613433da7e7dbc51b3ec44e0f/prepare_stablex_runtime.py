"""Freeze the existing science and adapt only reviewed caller interfaces. No fit."""
from pathlib import Path
from datetime import datetime, timezone
import ast, hashlib, json, shutil

R = Path(__file__).resolve().parents[1]
ORIGINAL = R/'model_dream/after_candidate_and_gradient_feedback'
ANCESTOR = R/'model_dream/frozen_episodic_94131dfff7a6/actual_engineering/run.py'
P = R/'model_dream/frozen_stablex_0422a20bf38d'
H = P/'actual_engineering'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v): Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n','utf-8')
assert sha(ORIGINAL/'source.py') == '0422a20bf38d334b5579e9604feef3baab15f9a7b470c9b3d1f806991539b047'
assert sha(ORIGINAL/'main.py') == 'd6fc98935ceaf8926310eb5f253ba0f451c18e2e7db4a33026391e6c1729b18a'
P.mkdir(exist_ok=False);H.mkdir()
manifest=json.loads((ORIGINAL/'MANIFEST.json').read_text('utf-8-sig'))
for name,meta in manifest['files'].items():
    assert sha(ORIGINAL/name)==meta['sha256'], name
    dest=P/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ORIGINAL/name,dest)
for name in ['MANIFEST.json','SOURCE_READY.json']:
    shutil.copyfile(ORIGINAL/name,P/name)

contract='''"""Changed-interface qualification only; caller persists complete raw states first.
All counters are unchanged learner-reported values, never fabricated estimates.
"""
import copy

def count(value,name,maximum):
    if type(value) is not int or not 0<=value<=maximum:raise ValueError(name+' genuine integer budget')
    return value

def qualify_returned_stage(result,stage,raw_persisted,selection_settings=None):
    if raw_persisted is not True:raise ValueError('Persist complete raw models/input/expected/curves before qualification')
    if stage not in ('selection','refit'):raise ValueError('Stage identity')
    d=result['diagnostics'];curves=result['curves'];settings=result['selected_settings']
    n=count(d['optimizer_updates'],'supervised updates',32)
    passes=count(d['actual_passes'],'fullbatch passes',32)
    primary=count(d['training_primary_VJPs'],'primary VJPs',32)
    weights=count(d['weight_optimizer_updates'],'weight updates',64)
    weight_vjps=count(d['training_weight_VJPs'],'weight VJPs',64)
    extra=count(d['extra_diagnostic_VJPs'],'diagnostic VJPs',0)
    if n not in (0,32) or passes!=n or primary!=n or weights!=(64 if n else 0) or weight_vjps!=weights or extra:raise ValueError('Finite source clocks/VJPs inconsistent')
    if len(curves)!=n+1 or [r['epoch'] for r in curves]!=list(range(n+1)):raise ValueError('Complete returned curve prefix required')
    if any(r.get('supervised_optimizer_updates')!=r['epoch'] for r in curves[1:]):raise ValueError('Perupdate supervised clock inconsistent')
    weight=d['weight_learning']
    if weight['optimizer_steps']!=weights or weight['training_weight_VJPs']!=weight_vjps:raise ValueError('Weight counter consistency')
    if n:
        trajectory=weight['weight_trajectory']
        if len(trajectory)!=65 or [r['step'] for r in trajectory]!=list(range(65)):raise ValueError('Complete X-only weight curve required')
        if not weight['trained_on_X_only'] or weight['labels_and_parent_used']:raise ValueError('X-only boundary')
        if not (.25-1e-12<=weight['weight_min']<=weight['weight_max']<=4+1e-12) or abs(weight['weight_mean']-1)>1e-12 or weight['ESS']<d['fit_rows']/4-1e-12:raise ValueError('Weight bounds/mass/ESS')
        if not d['initial_parameter_sha256'] or not d['used_weights_sha256']:raise ValueError('Initial predictor/used-weight provenance')
    elif d['initial_parameter_sha256'] is not None or d['used_weights_sha256'] is not None or weight.get('reason')!='ownrefit_selected_parent0_skips_both_optimizers':raise ValueError('Parent0 true optimizer skip')
    selected=count(settings['epochs'],'chosen bookend',32)
    if selected not in (0,32):raise ValueError('Only0vs32 checkpoints')
    if stage=='selection':
        if n!=32 or [r['epoch'] for r in curves if 'selection_time_mae_min' in r]!=[0,32]:raise ValueError('Selection only bookends0vs32')
    else:
        if selection_settings is None or settings!=selection_settings or n!=selected or any('selection_time_mae_min' in r for r in curves):raise ValueError('Frozen ownrefit no query labels')
    qualified=copy.deepcopy(d)
    qualified['training_loss_vjps']=primary+weight_vjps
    qualified['VJP_alias_provenance']='Sum unchanged source training_primary_VJPs and training_weight_VJPs; each checked against actual returned clocks'
    return qualified

def qualify_pair(stage_diagnostics):
    if len(stage_diagnostics)!=4:raise ValueError('Pair needs4 original learning_calls')
    supervised=sum(count(d['optimizer_updates'],'supervised updates',32) for d in stage_diagnostics)
    primary=sum(count(d['training_primary_VJPs'],'primary VJPs',32) for d in stage_diagnostics)
    weights=sum(count(d['weight_optimizer_updates'],'weight updates',64) for d in stage_diagnostics)
    wvjps=sum(count(d['training_weight_VJPs'],'weight VJPs',64) for d in stage_diagnostics)
    if supervised>128 or weights>256 or primary!=supervised or wvjps!=weights or primary+wvjps>384:raise ValueError('Finite pair source budget')
    for stage in ('selection','refit'):
        a,b=stage_diagnostics[(0 if stage=='selection' else 1)],stage_diagnostics[(2 if stage=='selection' else 3)]
        if a['optimizer_updates'] and b['optimizer_updates']:
            if a['initial_parameter_sha256']!=b['initial_parameter_sha256'] or a['weight_learning']['weights_sha256']!=b['weight_learning']['weights_sha256']:raise ValueError('Same-fit common init/X-only learned weight control')
    return dict(actual_fit_calls=4,optimizer_updates=supervised,weight_optimizer_updates=weights,training_primary_VJPs=primary,training_weight_VJPs=wvjps,training_loss_vjps=primary+wvjps,maximum_supervised_updates=128,maximum_weight_updates=256,maximum_training_VJPs=384,counter_scope='Source-reported counters, not OS profiler')
'''
(P/'runtime_contract.py').write_text(contract,'utf-8')

s=ANCESTOR.read_text('utf-8')
s=s.replace('Root-gated episodic cross-spout adaptation helper; finite reviewed execution ancestry retained.','Root-gated fit-X decorrelation caller; unchanged finite worker/cold shell ancestry retained.')
s=s.replace("qualification=load(P/'runtime_contract.py','_episodic_counters')","qualification=load(P/'runtime_contract.py','_stablex_counters')")
s=s.replace("source_sha256=sha(SCI),main_sha256=sha(SCI),helper_sha256", "source_sha256=sha(SCI),main_sha256=sha(SCI),numeric_source_sha256=sha(P/'source.py'),helper_sha256")
s=s.replace("if sha(SCI)!=sha(P/'main.py'):raise ValueError('Byte-identical Fishr science copy drift')", "if sha(SCI)!='d6fc98935ceaf8926310eb5f253ba0f451c18e2e7db4a33026391e6c1729b18a' or sha(P/'source.py')!='0422a20bf38d334b5579e9604feef3baab15f9a7b470c9b3d1f806991539b047':raise ValueError('Frozen wrapper/core drift')")
s=s.replace("required={'main.py','PROTOCOL.md','MODEL_DECISION.md','HISTORY_BINDINGS.json','GENERATED_REPORT.json','TENSOR_REPORT.json','runtime_contract.py','actual_engineering/run.py','actual_engineering/ANCESTRY_BINDINGS.json','actual_engineering/GENERATED_CALLER_REPORT.json'}", "required={'main.py','source.py','PROTOCOL.json','MANIFEST.json','ROOT_GATE.json','HISTORY_BINDINGS.json','GENERATED_REPORT.json','runtime_contract.py','actual_engineering/run.py','actual_engineering/ANCESTRY_BINDINGS.json','actual_engineering/GENERATED_CALLER_REPORT.json'}")
s=s.replace("raise ValueError('Incomplete episodic source/input/primitive gate')", "raise ValueError('Incomplete frozen source/input/primitive gate')")
# Keep inherited parent/indirect boundary audit checking intact. Require root to bind
# at least one fresh source review and one changed-interface runtime review.
s=s.replace("    return g\n\ndef fixed_probe_diagnostics", "    if not g.get('source_peer_review') or not g.get('runtime_peer_review') or any(rel not in g.get('audit_bindings',{}) for rel in (g['source_peer_review'],g['runtime_peer_review'])):raise ValueError('Fresh source/runtime peer hashes required')\n    manifest=json.loads((P/'MANIFEST.json').read_text(encoding='utf-8-sig'))\n    for rel,meta in manifest['files'].items():\n        target=(P/rel).resolve()\n        if not target.is_relative_to(P.resolve()) or sha(target)!=meta['sha256']:raise ValueError('Frozen manifest drift '+rel)\n    scientific=json.loads((P/'ROOT_GATE.json').read_text(encoding='utf-8-sig'))\n    if scientific.get('status')!='ROOT_APPROVED_ONE_BOUNDED_INTERNAL_PAIR' or scientific.get('source_peer_approved') is not True or scientific.get('outer_labels_authorized') is not False or scientific.get('automatic_fit_retry') is not False:raise ValueError('Scientific root-only gate boundary')\n    if scientific.get('resource_contract')!=dict(native_threads=1,interop_threads=1,preimport_gib=5.9,runtime_reserve_gib=5.,total_core_cap=20,unknown_worker_gib=1.4) or scientific.get('manifest_sha256')!=sha(P/'MANIFEST.json'):raise ValueError('Scientific resource/manifest gate')\n    for rel in ('source.py','main.py','PROTOCOL.json','GENERATED_REPORT.json'):\n        if scientific.get('source_bindings',{}).get(rel)!=sha(P/rel):raise ValueError('Scientific source gate '+rel)\n    return g\n\ndef fixed_probe_diagnostics")
s=s.replace("    else:raw,slope=model.values(fit_x,fit_parent)", "    else:\n        with module.torch.no_grad():value=model.net(module.torch.from_numpy(model.prep.transform(fit_x))).numpy()\n        slope=1.+value[:,0];raw=fit_parent[:,1]+value[:,0]*(fit_parent[:,1]-model.center)+model.scale*value[:,1]")
s=s.replace("module=load(SCI,'_original_adapter');np=module.np", "wrapper=load(SCI,'_original_adapter');module=wrapper._backend();np=module.np")
s=s.replace("module=load(SCI,'_zero_fit_cold_resume');exclusive_start", "wrapper=load(SCI,'_zero_fit_cold_resume');module=wrapper._backend();exclusive_start")
s=s.replace("module=load(SCI,'_cold_original_preimport');np=module.np", "wrapper=load(SCI,'_cold_original_preimport');module=wrapper._backend();np=module.np")
s=s.replace("vjps=sum(v['diagnostics']['training_VJP_calls'] for v in (selected,final))\n        if count>256 or steps>256 or vjps>512 or vjps!=2*steps:raise ValueError('Finite episodic arm budget')", "primary=sum(v['diagnostics']['training_primary_VJPs'] for v in (selected,final));weightsteps=sum(v['diagnostics']['weight_optimizer_updates'] for v in (selected,final));weightvjps=sum(v['diagnostics']['training_weight_VJPs'] for v in (selected,final));vjps=primary+weightvjps\n        if count>64 or steps>64 or weightsteps>128 or vjps>192 or primary!=steps or weightvjps!=weightsteps:raise ValueError('Finite source arm64supervised128weight192VJPs')")
s=s.replace("optimizer_updates=steps,training_loss_vjps=vjps", "optimizer_updates=steps,weight_optimizer_updates=weightsteps,training_primary_VJPs=primary,training_weight_VJPs=weightvjps,training_loss_vjps=vjps")
s=s.replace("('unadapted','adapted')", "('uniform','decorrelated')").replace("pending=['unadapted','adapted']", "pending=['uniform','decorrelated']")
s=s.replace("    if sum(v['actual_fit_calls'] for v in reports)>4 or sum(v['optimizer_updates'] for v in reports)>512 or sum(v['training_loss_vjps'] for v in reports)>1024:raise ValueError('Finite episodic pair4fits512updates1024VJPs')", "    if sum(v['actual_fit_calls'] for v in reports)>4 or sum(v['optimizer_updates'] for v in reports)>128 or sum(v['weight_optimizer_updates'] for v in reports)>256 or sum(v['training_loss_vjps'] for v in reports)>384:raise ValueError('Finite source pair4fits128supervised256weight384VJPs')\n    pair_qualified=None\n    if len(reports)==2:\n        stage_diagnostics=[json.loads((H/'PRIVATE'/arm/(stage+'_QUALIFIED_DIAGNOSTICS.json')).read_text('utf-8')) for arm in ('uniform','decorrelated') for stage in ('selection','refit')]\n        pair_qualified=qualification.qualify_pair(stage_diagnostics);write(H/'PAIR_QUALIFIED_COUNTERS.json',pair_qualified)")
s=s.replace("persisted_fit_reports=reports,resources=", "persisted_fit_reports=reports,qualified_pair_counters=pair_qualified,resources=")
# Counter checks must precede all8cold, so a mismatched control never gets a
# completed-pair cold receipt. Retain all completed stage files regardless.
start=s.index('    pair_qualified=None\n')
end=s.index('    complete=not pending',start)
block=s[start:end]
s=s[:start]+s[end:]
before=s.index('    # Both finite fitting children must have exited before any cold-finalization child.')
prefix="    reports=[]\n    for arm in ('uniform','decorrelated'):\n        p=H/'PRIVATE'/arm/'FIT_COMPLETE.json'\n        if p.exists():reports.append(json.loads(p.read_text(encoding='utf-8')))\n"
s=s[:before]+prefix+block+s[before:]
ast.parse(s)
(H/'run.py').write_text(s,'utf-8')
write(H/'ANCESTRY_BINDINGS.json',dict(status='CHANGED_INTERFACE_ONLY_IMMUTABLE_SHELL_REUSE',ancestor=str(ANCESTOR),ancestor_sha256=sha(ANCESTOR),shared_readonly={str((R/'model_dream/after_parent_interval_feedback/runtime_v2'/name).relative_to(R)):sha(R/'model_dream/after_parent_interval_feedback/runtime_v2'/name) for name in ['resource_guard.py','cold_attempts.py','execution_mutex.py','reservations.py']},unchanged_scope=['worker_template.learning_calls','selective_targets','resource guard','exact process identity/START','reservation mutex','unique cold attempts','persist-first raw states','two exited fit workers then8freshcold','no auto fit retry'],changed_scope=['wrapper._backend interface after gates','source primary/weight counter qualification','fixed affine probe using no_grad','uniform/decorrelated arm names','source manifest and scientific gate bindings'],source_manifest_sha256=sha(P/'MANIFEST.json'),source_sha256=sha(P/'source.py'),wrapper_sha256=sha(P/'main.py'),actual_fit_calls=0))
write(H/'SOURCE_READY.json',dict(status='RUNTIME_SOURCE_PREPARED_GENERATED_CALLER_CHECK_PENDING_ZERO_ACTUAL',prepared_utc=datetime.now(timezone.utc).isoformat(),helper_sha256=sha(H/'run.py'),counter_contract_sha256=sha(P/'runtime_contract.py'),source_manifest_sha256=sha(P/'MANIFEST.json'),actual_fit_calls=0,root_gate_created=False,science_source_unchanged=True))
print(str(H/'run.py'))
