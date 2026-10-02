"""Prepare a distinct, bounded hard-gradient-tree origin; no official training here."""
import sys,shutil,time,unittest
from common import ROOT,read,write,sha
source=ROOT/'grande_origin_v31_source';phase=ROOT/'grande_origin_v31';old=ROOT/'axial_origin_v30'
if phase.exists():raise FileExistsError('Preserve prior phase')
sys.path.insert(0,str(source));import test_grande
start=time.monotonic();result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(test_grande))
checks=dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),failures=len(result.failures),seconds=time.monotonic()-start)
write(source/'TESTS.json',checks)
if not result.wasSuccessful():raise ValueError('Engineering gate')
method='''# Independent hard gradient tree origin V31

Primary authors: https://github.com/s-marton/GRANDE
https://arxiv.org/html/2309.17130v3 Sections2,3.1--3.3.
Inspected author core implementation305--364:
https://raw.githubusercontent.com/s-marton/GRANDE/master/GRANDE/GRANDE.py
Author core sha53f58a980b751aca88ef61615d9e4b1904525952afcbed2678396c877f998064.
This is an independent small regression adaptation, not the authors' complete
training system or a replication of their classification benchmarks.

32 full non-oblivious depth3 binary trees have individual selector logits and
candidate threshold vectors at every node,8 leaf responses each. Hardmax yields
an EXACT one-hot feature forward; scaled softsign then round yields EXACT hard
binary splits. We implement declared identity backward STE operators. Selector
softmax and split softsign derivatives propagate in backward. These are biased
surrogate gradients; they are not finite derivatives of a hard discontinuous
forward function. Dense path products equal scalar tree traversal, mass1.
Thresholds initialize to FIT-feature quantiles. Input is21 continuous fields
standardized by FIT means/stds and FIT category one-hot+unknown. No labels enter
initialization of routing, no query stats, no ID order or hypothetical time.

Four same-initial-tensor/same-budget mechanisms isolate fixed-routing uniform
weights, learned-routing uniform weights, learned-routing global tree weights,
and learned-routing active-leaf-conditioned tree weights. The latter softmax
across estimators, exactly as the proposed instance weighting mechanism. Disabled
parameters remain allocated but do not count as active capacity. Old NODE V15
uses shared-depth soft entmax gates; this hard/non-oblivious/surrogate-gradient
representation is different. Narrow four task-directory homology search found
no GRANDE/GradTree implementation; no entire-history novelty claim.

Raw22 directdual ignores BOTH parent slots, including NaNs. LegalOOF Time branch
only uses its own row-excluded FIT parent as output offset and target residual;
query uses its own same-FIT teacher. Small random initial leaf values allow
route gradients immediately; a frozen identical initial tree bank is subtracted
so initial Time remains exactly T2. It is our random local reference, not a full
deployment checkpoint; it never trains. Old Iron exact throughout.

All official FIT rows exposed once per120 full-batch updates, Adam lr.01,
original-unit MAE normalized by FIT target means, gradient clip2. Fixed tree
count/depth/lr are not a parameter grid. Own-inner selects completed0/20/40/80/120
before label-blind outer refit. Every outer input excludes query truth, and
PRE_METRIC_GATE checks source/data/output and exact actual historical T2/forest
and V28 controls BEFORE outer truth. Query IDs physically absent from FIT and
upstream teacher FIT. Original689 never a search reward; devfold reuse explicit.

Codex diagnoses mechanisms; a finite Bayesian surrogate absorbs real own-fold
inner feedback to order two protected active-leaf weighting origins after fixed,
uniform and global mechanisms. Replay only actual observed trees. Exhaustion
is not learned stopping; related histories and uncalibrated controller noise
floor remain limitations. No claim of complete Dream-RSI/RRSI self-research.
No external weights/data, network inference, synthetic priors, RL or test labels.
'''
(source/'METHOD.md').write_text(method,encoding='utf8')
proposal=read(ROOT/'GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json')
proposal.update(status='implemented_pending_actual_FIT_gate',source_sha256=sha(source/'model.py'),
    prior_axial_report=str(old/'REPORT.json'),prior_axial_audit_pending=not (old/'AUDIT_COMPLETED.json').exists(),
    prior_axial_selected_mean_delta_vs_actual_strong=read(old/'REPORT.json')['aggregates'][0]['mean_delta_vs_actual_previous_winner'],
    actual_FIT_training_started=False,pre_official_training_repair='torch.quantile probabilities flattened to supported1D then restored, before any official data/freeze; tiny tests pass.',
    tests=checks,method=str(source/'METHOD.md'))
write(ROOT/'GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json',proposal)
phase.mkdir()
for a,b in [(ROOT/'common.py','common.py'),(source/'model.py','grande_model.py'),(old/'snapshot/embedding_model.py','embedding_model.py'),(old/'honest_model.py','honest_model.py'),(old/'launch.py','launch.py')]:shutil.copy2(a,phase/b)
for name in ('METHOD.md','PROPOSAL.md'):shutil.copy2(source/'METHOD.md',phase/name)
(phase/'test_grande.py').write_text((source/'test_grande.py').read_text().replace('from model import','from grande_model import'),encoding='utf8')
shutil.copy2(old/'test_embedding.py',phase/'test_embedding.py')
(phase/'run_checks.py').write_text((old/'run_checks.py').read_text().replace("('test_axial','test_embedding')","('test_grande','test_embedding')"),encoding='utf8')
(phase/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='numerical_embedding':
        from embedding_model import create as factory
    elif config['method']=='gradient_hard_tree':
        from grande_model import create as factory
    else:raise ValueError('Frozen finite hard gradient grammar')
    return factory(config)
''',encoding='utf8')
(phase/'worker.py').write_text((old/'worker.py').read_text().replace("'axial_context'","'gradient_hard_tree'"),encoding='utf8')
from model import recommended_configs
grammar=[dict(c) for c in read(old/'GRAMMAR.json') if c['method']!='axial_context']+recommended_configs()
for c in grammar:c['line']='gradient_hard_tree'
write(phase/'GRAMMAR.json',grammar)
initial=[c['id'] for c in grammar if c['method']!='gradient_hard_tree' or c['mechanism']!='learned_leaf']
newnames=[c['id'] for c in grammar if c['method']=='gradient_hard_tree']
controller=(old/'controller.py').read_text().replace("'axial_context'","'gradient_hard_tree'")
for key,value in [('SOURCES',"['common.py','router.py','worker.py','embedding_model.py','grande_model.py','honest_model.py']"),('INITIAL',repr(initial))]:
    start=controller.index(key+'=');end=controller.index('\n',start);controller=controller[:start]+key+'='+value+controller[end:]
controller=controller.replace("'feature_only','alternating','alternating_thinking','pc'","'fixed_uniform','learned_uniform','learned_global','learned_leaf'")
start=controller.index("            for name in ('E_direct_");end=controller.index('\n',start)
controller=controller[:start]+"            for name in "+repr(tuple(['E_direct_learned_periodic_attention','E_direct_learned_periodic_attention_pc']+newnames))+":"+controller[end:]
controller=controller.replace('actual_alternating_thinking_support_mask_checks_passed=True','actual_hard_route_and_declared_surrogate_checks_passed=True')
if 'axial_model' in controller or 'A_time_' in controller:raise ValueError('Old branches retained')
(phase/'controller.py').write_text(controller,encoding='utf8')
write(phase/'DATA_MANIFEST.json',read(old/'DATA_MANIFEST.json'));write(phase/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(phase/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
print(dict(phase=str(phase),grammar=len(grammar),initial=len(initial),unknown_leaf_weight_origins=len(grammar)-len(initial),training_started=False))
