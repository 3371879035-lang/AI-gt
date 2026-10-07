"""Focused stdlib/source contracts. Never import Torch/NumPy or decode models/data."""
import ast,copy,json,pathlib
H=pathlib.Path(__file__).resolve().parent
from metadata_contracts import cold_errors,pair_initial,teacher_scope
def rejected(fn):
    try:fn()
    except (ValueError,KeyError):return
    raise AssertionError('Expected rejection')
def main():
    checks=[]
    def passed(name):checks.append(name)
    teacher_scope([0,1,2],[3],[0,1,2],[0,1,2],[0,1,2],'supervised_self_fit_anchor');passed('Declared supervised selfFIT allowed, not OOF')
    rejected(lambda:teacher_scope([0,1,2],[3],[0,1,2],[3],[0,1,2],'supervised_self_fit_anchor'));passed('SelfFIT cannot use query predictions for train anchor')
    teacher_scope([0,1,2],[3],[0,1],[2],[0,1],'row_excluded_oof');passed('Honest current stage row-excluded OOF')
    rejected(lambda:teacher_scope([0,1,2],[3],[0,1,2],[2],[0,1,2],'row_excluded_oof'));passed('False OOF own-label path rejected')
    rejected(lambda:teacher_scope([0,1,2],[3],[0,1,2],[0],[0,3],'supervised_self_fit_anchor'));passed('Indirect query label ancestor rejected')
    cold_errors(True,1e-8,1e-4);passed('Native precision boundary inclusive')
    rejected(lambda:cold_errors(False,0,0));rejected(lambda:cold_errors(True,0,.00010001));rejected(lambda:cold_errors(True,1.0001e-8,0));passed('Fresh nonexact/order batch overshoot rejected')
    base={k:k for k in ('stage','optimizer','sharp_radius','learning_rate','weight_decay','batch_size','gradient_clip','freeze_bodies','initial_state_sha256','initial_anchor_state_sha256','epoch0_query_sha256','order_sha256','parent_recipe_hash','parent_stage_hash','data_hash','stage_boundary','source_sha256','replay_receipt_sha256')}
    base.update(epochs=20,seed=261002,serving_reads_training_anchor=False)
    a=dict(base,training_anchor_use_kind='row_excluded_oof');b=dict(base,training_anchor_use_kind='supervised_self_fit_anchor')
    pair_initial([a,b]);passed('Same modelstate, epoch0 query, batches, source/fit recipe')
    for key in ('initial_state_sha256','epoch0_query_sha256','order_sha256','epochs','seed'):
        other=copy.deepcopy(b);other[key]='changed';rejected(lambda:pair_initial([a,other]))
    passed('Init/query/order/clock/seed drift rejected')
    trees={p.name:ast.parse(p.read_text('utf-8-sig')) for p in H.glob('*.py')}
    for name in ('full_replayer.py','prepare_worker.py','fit_worker.py','cold_worker.py','scorer.py','run.py','replay_controller.py'):
        compile(trees[name],name,'exec')
    passed('All new runtime entrypoints compile without numeric import')
    learner=trees['learner.py'];cls=next(n for n in learner.body if isinstance(n,ast.ClassDef) and n.name=='FitOnly')
    constructor=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    assert [a.arg for a in constructor.args.args]==['self','model','fit_x','fit_time','fit_base'];passed('Actual learner API has no query X/y/parent')
    replayer=(H/'full_replayer.py').read_text('utf-8')
    assert all(t not in replayer for t in ('fit_predict(','.fit(','load_dataset(','.mkdir(','np.save','torch.save'))
    passed('Replayer no trainer/data loader/cache writing path')
    for name in ('fit_worker.py','cold_worker.py','prepare_worker.py'):
        text=(H/name).read_text('utf-8');assert 'selective_targets' not in text and "z['y']" not in text and 'selection_y' not in text
        assert text.index('verify_reservation(')<text.index('import numpy')
    passed('Worker ledger verification precedes numeric IO; no target decoder')
    assert 'np.array_equal(query,arrays[\'query_parent\'])' in (H/'prepare_worker.py').read_text('utf-8')
    assert 'np.array_equal(fresh,expected)' in (H/'cold_worker.py').read_text('utf-8');passed('Parent epoch0/sameorder cold exact are separate hard gates')
    fit=(H/'fit_worker.py').read_text('utf-8');assert 'range(1,c.EPOCHS+1)' in fit and 'best_epoch' not in fit and 'selection_y' not in fit
    assert 'TRAJECTORY_MANIFEST.json' in fit and 'INITIAL.pt' in fit and 'EXPECTED.npy' in fit;passed('Fixed20 all21 states/predictions saved; no epoch chooser')
    control=(H/'replay_controller.py').read_text('utf-8');assert "launch('prepare_worker.py'" in control and 'fit_worker.py' not in control and 'scorer.py' not in control
    passed('Independent bounded replay controller cannot launch fit/scorer')
    scorer=(H/'scorer.py').read_text('utf-8');assert 'raw=selective(np)(dataset,protocol[\'rows\'],b)' in scorer and 'from learner' not in scorer and 'FullFunction' not in scorer
    passed('B-only independent scorer has no numeric model loader')
    prepare=(H/'prepare_worker.py').read_text('utf-8');assert prepare.index('initial.network.eval()')<prepare.index('initial.network.delta(')
    passed('Actual epoch0 comparison eval on both networks; no epochs0 shortcut')
    result=dict(status='PASS',groups=len(checks),checks=checks,official_arrays_decoded=0,official_model_loads=0,official_fits=0,numeric_imports=0,
        scope='Stdlib metadata/source contracts; actual parent replay/SAM training/cold not executed')
    (H/'CONTRACT_REPORT.json').write_text(json.dumps(result,indent=2)+'\n','utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
