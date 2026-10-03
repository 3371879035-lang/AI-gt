"""Fixed-clock dev1 replication adapter; training graph and numeric recipe unchanged.

No data IO, model loading, or numerical import until a root-gated caller requests
fit_predict/Model. Inner truth is withheld from the training backend entirely.
"""
import importlib.util,pathlib,hashlib,math
HERE=pathlib.Path(__file__).resolve().parent
FIXED_EPOCH=26
FIXED_SEED=2026100307
BACKEND_SHA="28deed47d36d0022e874a624e7ee317f2fa852705ee02ee06895bd0c81e58b68"
GRAPH_SHA="7bf7ae2f2ef5db12611cf0f8a4f83891923f3c6c55fe06be18696db873de904a"
_cached=None

def _backend():
    global _cached
    if _cached is None:
        for rel,expected in (("adapter/main.py",BACKEND_SHA),("source.py",GRAPH_SHA)):
            if hashlib.sha256((HERE/rel).read_bytes()).hexdigest()!=expected:raise ValueError("Frozen scientific source drift")
        spec=importlib.util.spec_from_file_location("_fixedclock_companion_backend",HERE/"adapter/main.py")
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);_cached=module
    return _cached

def __getattr__(name):
    if name in ("Model","Prep","np","torch","g","DEFAULTS"):
        return getattr(_backend(),name)
    raise AttributeError(name)

def _metric(pred,truth):
    if len(pred)!=len(truth) or not len(truth):raise ValueError("Inner row match")
    errors=[]
    for p,y in zip(pred,truth):
        if len(p)!=2 or len(y)!=2 or any(not math.isfinite(float(v)) or float(v)<=0 for v in y):raise ValueError("Positive inner labels")
        errors.append(abs(float(p[1])-float(y[1])))
    return sum(errors)/len(errors)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError("Worker stage XOR")
    if set(config)!={"arm"} or config["arm"] not in ("detached_companion","shared_companion"):raise ValueError("Fixed paired arms")
    if isinstance(seed,bool) or int(seed)!=seed or int(seed)!=FIXED_SEED:raise ValueError("Fixed inherited seed")
    parent_metric=None if selection_y is None else _metric(query_parent,selection_y)
    m=_backend(); settings={**m.DEFAULTS,"arm":config["arm"],"epochs":FIXED_EPOCH}
    if selected_settings is not None:
        if selected_settings!=settings or type(selected_settings["epochs"]) is not int:raise ValueError("Immutable26 epoch refit")
    # Both original worker stages execute the same prefix. Inner truth is never
    # forwarded to backend; there is no inner-selected checkpoint/early stop.
    result=m.fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=settings,callback=callback)
    if result["selected_settings"]!=settings or result["diagnostics"]["actual_passes"]!=FIXED_EPOCH:raise ValueError("Fixedclock backend execution")
    result["diagnostics"].update(fixed_clock_replication=True,clock_source="Predeclared after exposed dev0; shared selected26, not chosen on dev1",inner_labels_used_for_checkpoint=False,inner_labels_used_for_early_stop=False,inner_labels_forwarded_to_backend=False,protocol_stage="fixed_inner_evaluation" if selection_y is not None else "ownrefit")
    if selection_y is not None:
        final_metric=_metric(result["prediction"],selection_y)
        result["curves"][0]["selection_time_mae_min"]=parent_metric
        result["curves"][-1]["selection_time_mae_min"]=final_metric
        result["diagnostics"].update(fixed_inner_parent_mae_min=parent_metric,fixed_inner_final_mae_min=final_metric,intermediate_inner_metrics_not_computed=True)
    return result
