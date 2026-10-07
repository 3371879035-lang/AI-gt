"""Changed-interface qualification only; caller persists complete raw states first.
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
