"""Stdlib fake returned-stage replay; zero numerical imports, no actual helper launch."""
import ast,hashlib,json,os,pathlib,tempfile,types
H=pathlib.Path(__file__).resolve().parent;source=(H/'run.py').read_text('utf-8');tree=ast.parse(source);wanted={'sha','json_scalar','write','verify_persisted','persist_stage','StagePersistProxy'}
nodes=[v for v in tree.body if isinstance(v,(ast.FunctionDef,ast.ClassDef)) and v.name in wanted];assert len(nodes)==len(wanted)
ns=dict(pathlib=pathlib,hashlib=hashlib,json=json,os=os);exec(compile(ast.Module(body=nodes,type_ignores=[]),'<isolated helper primitives>','exec'),ns)
class FakeNP:
    def save(self,p,v):pathlib.Path(p).write_text(json.dumps(v),'utf-8')
    def savez(self,p,**v):pathlib.Path(p).write_text(json.dumps(v),'utf-8')
class FakeModel:
    def save(self,p):pathlib.Path(p).write_text('GENERATED_MOCK_NO_REAL_MODEL','utf-8')
    def predict(self,x,parent):return parent
returned=dict(model=FakeModel(),terminal_model=FakeModel(),curves=[dict(epoch=0)],diagnostics=dict(actual_passes=0,optimizer_updates=0),selected_settings=dict(epochs=0))
module=types.SimpleNamespace(dependencies=lambda:(FakeNP(),None,None),fit_predict=lambda *a,**k:returned)
groups=[]
with tempfile.TemporaryDirectory(dir=H) as temp:
    p=pathlib.Path(temp);state=dict(phase='input',completed_stages=[])
    def probe(*args):
        stage='selection' if state['phase'].startswith('selection') else 'refit';receipt=p/(stage+'_PERSISTED.json');assert receipt.exists()
        obj=json.loads(receipt.read_text('utf-8'));assert all(ns['sha'](p/name)==digest for name,digest in obj['file_sha256'].items());return dict(mock=True,no_additional_fit=True)
    ns['fixed_probe_diagnostics']=probe;proxy=ns['StagePersistProxy'](module,p,state)
    args=({'arm':'ordered'},[[1]],[[2,3]],[[2,3]],[[1]],[[2,3]],['spout_no'],61)
    proxy.fit_predict(*args,selection_y=[[2,3]]);assert state['completed_stages']==['selection'];proxy.fit_predict(*args,selected_settings={'epochs':0});assert ns['verify_persisted'](p)
    groups.append(dict(name='selection_and_ownrefit_saved_before_probes',four_model_artifacts=True,zero_training=True))
    model=p/'selected.json';model.write_text('MOCK_CORRUPTION','utf-8')
    try:ns['verify_persisted'](p)
    except ValueError:pass
    else:raise AssertionError('Hash corruption accepted')
    groups.append(dict(name='persisted_hash_tamper_rejected',pass_all=True))
assert "StagePersistProxy(module,directory,state)" in source and "decoder.selective_targets" in source and "np.isnan(y[va]).all()" in source
assert "root_verified_fit_parent_row_excluded" in source and "root_verified_query_parent_excluded" in source and '4678' in source
assert "--resume-cold" in source and "held_execution=execution.acquire(R)" in source and "verify_persisted(directory)" in source
groups.append(dict(name='static_v3_boundary_and_cold_ancestry',not_actual_process_test=True))
report=dict(status='GENERATED_FAKE_STAGE_REPLAY_PASS',helper_sha256=hashlib.sha256((H/'run.py').read_bytes()).hexdigest(),groups=groups,numeric_imports=0,official_data_or_checkpoint_loads=0,actual_fits=0,process_launches=0,scope='Real OS mutex/actual originalworker call/target decode/cold child not executed. Byte-identical reviewed v3 modules retained; generated persistence replay only.')
(H/'GENERATED_REPLAY_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report,indent=2))
