"""Use audited row-excluded T2 means, never full-FIT predictions for FIT errors."""
import importlib.util,shutil
from pathlib import Path
import numpy as np
from common import ROOT,read,write,sha

DEST=ROOT/'t2_offset_v4'
OLD=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5'
BANK=ROOT.parent/'context_dream_20261001/data'
if DEST.exists():
    raise FileExistsError('Do not overwrite/restart an existing stage')
audit=read(ROOT/'T2_BASE_AUDIT.json')
if not audit.get('valid'):
    raise ValueError('Actual independent teacher audit not valid')
gate=read(ROOT/'t2_residual_v4/READY.json')
if not gate['passed'] or sha(ROOT/'t2_residual_v4/model.py')!=gate['source_sha256']:
    raise ValueError('Actual implementation check/source binding required')
spec=importlib.util.spec_from_file_location('t2_residual',ROOT/'t2_residual_v4/model.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
grammar=module.recommended_configs()
for cfg in grammar:cfg['line']='t2_function'
initial=[c['id'] for c in grammar[:2]]
control=grammar[0]['id']
DEST.mkdir();(DEST/'data').mkdir()
canonical=dict(np.load(BANK/'dataset.npz',allow_pickle=False))
old=read(OLD/'SESSION.json');plans={};parents={}
for fold,plan in old['plans'].items():
    parent_path=BANK/'parents'/fold/'predictions.npz'
    parent=dict(np.load(parent_path,allow_pickle=False))
    parents[fold]=dict(path=str(parent_path),sha256=sha(parent_path))
    new=dict(plan)
    for stage,keys in [('inner',('selection_train_idx','selection_valid_idx','selection_train_oof','selection_valid_pred')),
                       ('outer',('train_idx','valid_idx','train_oof','valid_pred'))]:
        oldpath=Path(plan[stage])
        if sha(oldpath)!=plan[stage+'_sha256']:
            raise ValueError('Actual historical raw data changed')
        data=dict(np.load(oldpath,allow_pickle=False))
        fit,query,fitmean,querymean=[parent[k] for k in keys]
        if set(fit)&set(query):raise ValueError('FIT/query index overlap')
        for key,value in [('fit_x',canonical['X'][fit]),('fit_y',canonical['y'][fit]),
                          ('fit_ids',canonical['ids'][fit]),('query_x',canonical['X'][query]),
                          ('query_ids',canonical['ids'][query])]:
            if not np.array_equal(data[key],value):
                raise ValueError('Raw features/targets/IDs differ from canonical actual parent: '+fold+'/'+stage+'/'+key)
        if fitmean.shape!=(len(fit),2) or querymean.shape!=(len(query),2):
            raise ValueError('Need actual dual-target OOF and query means')
        if not np.isfinite(fitmean).all() or not np.isfinite(querymean).all() or (fitmean<=0).any() or (querymean<=0).any():
            raise ValueError('Invalid actual means')
        if stage=='inner' and not np.array_equal(data['parent_prediction'],querymean):
            raise ValueError('Actual query baseline differs from matched inner T2')
        if stage=='outer':
            # NPZ is lazy: load only the parent prediction entry, not truth.
            with np.load(OLD/'metrics_only'/f'{fold}.npz',allow_pickle=False) as reference:
                reference_mean=reference['parent']
            if not np.array_equal(reference_mean,querymean):
                raise ValueError('Actual query baseline differs from matched outer T2')
        data['fit_x']=np.column_stack((data['fit_x'],fitmean))
        data['query_x']=np.column_stack((data['query_x'],querymean))
        path=DEST/'data'/f'{fold}_{stage}_blind.npz'
        np.savez_compressed(path,**data)
        new[stage]=str(path);new[stage+'_sha256']=sha(path)
    plans[fold]=new
write(DEST/'DATA_MANIFEST.json',dict(plans=plans,parents=parents,
    audited_source_sha256=sha(ROOT/'T2_BASE_AUDIT.json'),canonical_sha256=sha(BANK/'dataset.npz'),
    no_outer_truth_in_worker=True,fit_baseline='row-excluded actual T2 OOF',
    query_baseline='actual T2 model fitted only on corresponding FIT',
    source_development_folds_reused=True,original689_used=False))
for name in ['common.py','worker.py','launch.py']:
    shutil.copy2(ROOT/name,DEST/name)
shutil.copy2(ROOT/'t2_residual_v4/model.py',DEST/'residual_model.py')
test=(ROOT/'t2_residual_v4/test_model.py').read_text(encoding='utf-8')
test=test.replace('from model import','from residual_model import').replace('import model\n','import residual_model as model\n')
(DEST/'test_residual.py').write_text(test,encoding='utf-8')
shutil.copy2(ROOT/'t2_residual_v4/METHOD.md',DEST/'METHOD.md')
(DEST/'router.py').write_text('def create(config):\n    from residual_model import create as factory\n    return factory(config)\n',encoding='utf-8')
checks=(ROOT/'run_checks.py').read_text(encoding='utf-8').replace("('test_tabm','test_rfm','test_robust_kernel')","('test_residual',)")
(DEST/'run_checks.py').write_text(checks,encoding='utf-8')
source=(ROOT/'controller.py').read_text(encoding='utf-8')
replacements={
 "OLD=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5'":"OLD=ROOT.parents[1]/'aggressive_origin_20261002/joint_kernel_v5'",
 "SOURCES=['common.py','router.py','worker.py','legacy_kernel.py','tabm_model.py','rfm_model.py','robust_kernel_model.py']":"SOURCES=['common.py','router.py','worker.py','residual_model.py']",
 "INITIAL=['M_single','M_shared','F_fixed','F_full','K_gaussian','K_student']":"INITIAL="+repr(initial),
 "old=read(OLD/'SESSION.json')":"old=read(OLD/'SESSION.json');old['plans']=read(ROOT/'DATA_MANIFEST.json')['plans']",
 "keys=('tabm','rfm','robust_kernel')":"keys=('t2_function',)",
 "mechanisms=('piecewise','joint','diagonal','full','student','wmape','time_only')":"mechanisms=('random','head','full','imq','function')",
 "('tabm','rfm','robust_kernel')":"('t2_function',)",
 "[('tabm','M_single'),('rfm','F_fixed'),('robust_kernel','K_gaussian')]":"[('t2_function',"+repr(control)+")]",
 "if choice['config']['id']=='K_gaussian' and choice['role']=='control':":"if choice['role']=='control':",
 "            archived=dict(np.load(OLD/'results'/f'outer_J_learned_{fold}'/'prediction.npz',allow_pickle=False))\n            control_ok.append(np.array_equal(prediction['prediction'],archived['prediction']))":
 "            control_ok.append(np.array_equal(prediction['prediction'],metric_data['parent']))",
 "Historical Gaussian control failed byte-exact reproduction":"Actual T2 dual-target mean control failed byte-exact reproduction",
 "gaussian_historical_controls_byte_exact=True":"actual_T2_controls_byte_exact=True",
}
for oldtext,newtext in replacements.items():
    if oldtext not in source:raise ValueError('Missing exact new-controller anchor: '+oldtext)
    source=source.replace(oldtext,newtext)
(DEST/'controller.py').write_text(source,encoding='utf-8')
write(DEST/'GRAMMAR.json',grammar);write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text('''# Change supervision and the actual starting mean

V3 is fully completed and read: pair Attention improves its weak additive control but is below actual T2; all-pairs covariance loses to stronger historical Gaussian; parameter tangent has positive inner increments but outer -0.0083254486 vs actual GP. FIT-trained residual teacher had the worst fold. Thus do not repeat GP/tangent parameter sweeps.

Use actual T2 as the function mean, and genuine row-excluded FIT OOF predictions to define dual-target log(y/base) residual supervision. This is not the first use of T2 OOF in this repository. The new mechanisms are analytic dual-output function residual priors: random-head comparator, parameter-shared tangent covariance, and conditioned IMQ finite function prior. Random teachers are not trained on residual truth. FIT coordinates/knots and posterior hyperparameters only use legal FIT. Query features include the two predictions from the actual T2 models fitted on that FIT, never query truth. The row-excluded baseline origin cannot be proven by model.py from numbers: DATA_MANIFEST and independently verified T2_BASE_AUDIT supply that evidence.

Each fold selects graph/steps using only own inner feedback then independently refits outer, with actual T2 control bit-exact. Reused development folds and historical fixed epoch selection are disclosed. Full data OOF and full-test baseline artifacts have been audited; full candidate still requires actual residual fit, runtime wrapping, 322 export, offline fresh inference and format checks. No official rewards, original689 access or automatic contest upload.
''',encoding='utf-8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
publisher=(ROOT/'function_space_v3/publish.py').read_text(encoding='utf-8')
publisher=publisher.replace('Add field-graph, ANOVA covariance and tangent-function structural research','Change dual-target residual supervision to actual row-excluded T2 means')
(DEST/'publish.py').write_text(publisher,encoding='utf-8')
print(str(DEST));print('canonical raw/ID/actual parent bindings all exact')
