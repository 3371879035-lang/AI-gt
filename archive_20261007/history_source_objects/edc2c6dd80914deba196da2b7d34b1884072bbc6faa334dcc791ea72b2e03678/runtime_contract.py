"""Stdlib-only minimal qualification adapter; never fits/imports science/launches.
Caller persists raw returned states BEFORE this function. Alias is actual reported
training_VJP_calls, never estimated as a fabricated missing counter.
"""
import copy

def genuine_count(value,name,upper):
    if type(value) is not int or not 0<=value<=upper:raise ValueError(name+' must genuine bounded integer')
    return value

def qualify_returned_stage(result,stage,raw_persisted,selection_settings=None):
    if raw_persisted is not True:raise ValueError('Persist raw models/curves/diagnostics before qualification')
    if stage not in ('selection','refit'):raise ValueError('Stage identity')
    d=result['diagnostics'];curves=result['curves'];settings=result['selected_settings']
    n=genuine_count(d['optimizer_updates'],'updates',128)
    passes=genuine_count(d['actual_passes'],'passes',128)
    vjps=genuine_count(d['training_VJP_calls'],'reported trainingVJP',256)
    if passes!=n or vjps!=2*n or len(curves)!=n+1:raise ValueError('Actual fullbatch/VJP/curve budget inconsistency')
    if [v['epoch'] for v in curves]!=list(range(n+1)):raise ValueError('Complete returned prefix missing')
    if sum(v['training_VJP_calls'] for v in curves[1:])!=vjps:raise ValueError('Perupdate reportedVJP sum disagrees')
    if any(v['training_VJP_calls']!=2 for v in curves[1:]):raise ValueError('Not two actual VJPs/update')
    selected=genuine_count(settings['epochs'],'selectedclock',128)
    if stage=='selection' and selected>n:raise ValueError('Selected unexecuted clock')
    if stage=='refit':
        if selection_settings is None or settings!=selection_settings or n!=selected:raise ValueError('Ownfit settings/update contract')
    if 'training_loss_vjps' in d and d['training_loss_vjps']!=vjps:raise ValueError('Conflicting existing VJP alias')
    qualified=copy.deepcopy(d)
    qualified['training_loss_vjps']=vjps
    qualified['VJP_alias_provenance']='Direct unchanged reported training_VJP_calls; checked against every returned update row'
    return qualified

def qualify_pair(stage_diagnostics):
    if len(stage_diagnostics)!=4:raise ValueError('Complete pair needs4 original fitcalls')
    updates=sum(genuine_count(d['optimizer_updates'],'updates',128) for d in stage_diagnostics)
    vjps=sum(genuine_count(d['training_loss_vjps'],'reportedVJP',256) for d in stage_diagnostics)
    if updates>512 or vjps>1024 or vjps!=2*updates:raise ValueError('Finite total budget')
    return {'actual_fit_calls':4,'optimizer_updates':updates,'training_loss_vjps':vjps,'counter_scope':'Validated learner-reported counters, not OS profiler','maximum_updates':512,'maximum_training_VJPs':1024}
