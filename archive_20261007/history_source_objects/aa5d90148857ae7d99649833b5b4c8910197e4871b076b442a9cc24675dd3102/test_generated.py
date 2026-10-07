"""Generated fake-backend protocol contracts: no numeric/runtime/data/model/spawn."""
import pathlib,importlib.util,json,copy,hashlib,ast
HERE=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("_clock_contract",HERE/"main.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Fake:
    DEFAULTS={"arm":"detached_companion","lr":.001,"max_epochs":180}
    calls=[]
    @classmethod
    def fit_predict(cls,*a,**k):
        cls.calls.append((a,k));assert k["selection_y"] is None
        return dict(prediction=copy.deepcopy(a[5]),selected_settings=copy.deepcopy(k["selected_settings"]),curves=[dict(epoch=i) for i in range(27)],diagnostics=dict(actual_passes=26))
m._cached=Fake
x=[[0.],[1.]];y=[[10.,20.],[11.,21.]];p=[[10.,22.],[11.,23.]];labels=[[10.,24.],[11.,25.]];groups=[]
for arm in ("detached_companion","shared_companion"):
    r=m.fit_predict({"arm":arm},x,y,p,x,p,["a"],2026100307,selection_y=labels)
    assert Fake.calls[-1][1]["selected_settings"]["epochs"]==26
    assert not r["diagnostics"]["inner_labels_used_for_checkpoint"]
    assert r["diagnostics"]["fixed_inner_final_mae_min"]==2.
    assert sum("selection_time_mae_min" in v for v in r["curves"])==2
    settings=r["selected_settings"]
    ref=m.fit_predict({"arm":arm},x,y,p,x,p,["a"],2026100307,selected_settings=settings)
    assert ref["diagnostics"]["protocol_stage"]=="ownrefit"
    groups.append("selection_fixed26_then_ownrefit26_"+arm)
count=len(Fake.calls)
for bad in (25,27,True,26.):
    try:m.fit_predict({"arm":"detached_companion"},x,y,p,x,p,["a"],2026100307,selected_settings={**Fake.DEFAULTS,"epochs":bad})
    except ValueError:pass
    else:raise AssertionError("Clock drift")
assert len(Fake.calls)==count;groups.append("wrong_and_noninteger_clock_rejected_before_backend")
for seed in (1,True):
    try:m.fit_predict({"arm":"detached_companion"},x,y,p,x,p,["a"],seed,selection_y=labels)
    except ValueError:pass
    else:raise AssertionError("Seed drift")
try:m.fit_predict({"arm":"detached_companion"},x,y,p,x,p,["a"],2026100307,selection_y=[[10.,float("nan")]])
except ValueError:pass
else:raise AssertionError("Malformed inner")
assert len(Fake.calls)==count;groups.append("seed_and_inner_shape_finite_positive_failclosed")
r1=m.fit_predict({"arm":"detached_companion"},x,y,p,x,p,["a"],2026100307,selection_y=labels)
r2=m.fit_predict({"arm":"detached_companion"},x,y,p,x,p,["a"],2026100307,selection_y=[[10.,120.],[11.,121.]])
assert r1["selected_settings"]==r2["selected_settings"] and r1["prediction"]==r2["prediction"]
assert Fake.calls[-1][1]==Fake.calls[-2][1];groups.append("inner_label_change_cannot_reselect_or_enter_backend")
for pth in HERE.rglob("*.py"):ast.parse(pth.read_text("utf-8"))
assert hashlib.sha256((HERE/"adapter/main.py").read_bytes()).hexdigest()==m.BACKEND_SHA
assert hashlib.sha256((HERE/"source.py").read_bytes()).hexdigest()==m.GRAPH_SHA
groups.append("AST_and_exact_frozen_scientific_copy_hashes")
report=dict(status="GENERATED_STDLIB_FAKE_BACKEND_PASS",groups=groups,cases=len(groups),numeric_imports=0,actual_fits=0,official_targets=0,model_loads=0,process_launches=0,source_sha256=hashlib.sha256((HERE/"main.py").read_bytes()).hexdigest(),scope="Protocol/wrapper only; copied graph numerical contracts inherited, not rerun. Fixed-clock actual learning/cold remains root gated.")
(HERE/"GENERATED_REPORT.json").write_text(json.dumps(report,indent=2)+"\n","utf-8");print(json.dumps(report))
