"""Independent modelDream owned MetaBalance update adaptation; no official IO.

This stdlib wrapper withholds inner truth from numerical backend. Source-only
status is deliberate: an exact root-authored ROOT_GATE must exist before any
backend import. There is no worker-launcher or self-authorized actual fit here.
"""
import importlib.util,pathlib,hashlib,json,math
HERE=pathlib.Path(__file__).resolve().parent
FIXED_EPOCH=26
FIXED_SEED=2026100307
ARMS=('raw_shared','metabalance_shared')
REQUIRED=('source.py','gradient_rule.py','gradient_torch.py','adapter/main.py','main.py','PROTOCOL.json','GENERATED_REPORT.json')
_cached=None


def _backend():
    global _cached
    if _cached is None:
        gate=json.loads((HERE/'ROOT_GATE.json').read_text('utf-8'))
        if gate.get('status')!='ROOT_APPROVED_BOUNDED_ACTUAL_PAIR' or gate.get('root_source_review_approved') is not True:raise ValueError('Root source authorization required')
        bindings=gate.get('source_bindings',{})
        for rel in REQUIRED:
            if bindings.get(rel)!=hashlib.sha256((HERE/rel).read_bytes()).hexdigest():raise ValueError('Root source binding drift: '+rel)
        if gate.get('manifest_sha256')!=hashlib.sha256((HERE/'MANIFEST.json').read_bytes()).hexdigest():raise ValueError('Manifest drift')
        if gate.get('outer_labels_authorized') is not False or gate.get('automatic_fit_retry') is not False:raise ValueError('Root label/retry boundary')
        spec=importlib.util.spec_from_file_location('_metabalance_companion_backend',HERE/'adapter/main.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);_cached=module
    return _cached


def __getattr__(name):
    if name in ('Model','Prep','np','torch','g','DEFAULTS'):return getattr(_backend(),name)
    raise AttributeError(name)


def _metric(pred,truth):
    if len(pred)!=len(truth) or not len(truth):raise ValueError('Inner row match')
    errors=[]
    for p,y in zip(pred,truth):
        if len(p)!=2 or len(y)!=2 or any(not math.isfinite(float(v)) or float(v)<=0 for v in y):raise ValueError('Positive inner labels')
        errors.append(abs(float(p[1])-float(y[1])))
    return sum(errors)/len(errors)


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Original worker stage XOR')
    if set(config)!={'arm'} or config['arm'] not in ARMS:raise ValueError('Fixed pair')
    if isinstance(seed,bool) or int(seed)!=seed or int(seed)!=FIXED_SEED:raise ValueError('Inherited fixed seed')
    parent_metric=None if selection_y is None else _metric(query_parent,selection_y)
    m=_backend();settings={**m.DEFAULTS,'arm':config['arm'],'epochs':FIXED_EPOCH}
    if selected_settings is not None and (selected_settings!=settings or type(selected_settings['epochs']) is not int):raise ValueError('Immutable26 ownrefit')
    result=m.fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=settings,callback=callback)
    if result['selected_settings']!=settings or result['diagnostics']['actual_passes']!=26:raise ValueError('Clock drift')
    result['diagnostics'].update(fixed_clock=True,inner_labels_forwarded_to_backend=False,inner_checkpoint_selection=False,inner_early_stop=False,protocol_stage='inner_endpoint_only' if selection_y is not None else 'ownrefit')
    if selection_y is not None:
        final_metric=_metric(result['prediction'],selection_y)
        result['curves'][0]['selection_time_mae_min']=parent_metric
        result['curves'][-1]['selection_time_mae_min']=final_metric
        result['diagnostics'].update(fixed_inner_parent_mae_min=parent_metric,fixed_inner_final_mae_min=final_metric,intermediate_inner_metrics_not_computed=True)
    return result
