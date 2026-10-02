"""New allocation, source-bound controls and finite shared-graph exploration."""
import sys,shutil,time,unittest
from common import ROOT,read,write,sha
source=ROOT/'relation_graph_v34';phase=ROOT/'relation_origin_v34';old=ROOT/'arithmetic_origin_v33'
if phase.exists():raise FileExistsError('Never replace an existing phase')
sys.path.insert(0,str(source));import test_relation
start=time.monotonic()
r=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(test_relation))
checks=dict(passed=r.wasSuccessful(),tests=r.testsRun,errors=len(r.errors),failures=len(r.failures),seconds=time.monotonic()-start)
write(source/'TESTS.json',checks)
if not r.wasSuccessful():raise ValueError('Independent graph engineering gate')
method='''# Shared relation graph V34

Primary: https://arxiv.org/html/2211.16887v2 sections3.1/3.2/4.2.
https://github.com/jyansir/t2g-former
https://raw.githubusercontent.com/jyansir/t2g-former/master/bin/t2g_former.py
lines75-229/344-375. This is an independent small regression adaptation,
not authors' full implementation or benchmark reproduction. Official FIT only,
random initialization, no outside weights/data or synthetic foundation prior.

21 distinct numerical affine32D embeddings plus FIT-category token and CLS.
Two 32D blocks, 4heads, pre-LN, shared sample head/tail linear, learned diagonal
relation and value projection. Perhead global column head/tail10D normalized
cosine with scalar bias -> sigmoid -> hard threshold .5. Straight-through
sigmoid gradient, exact hard forward. Row is query/head, column is key/tail.
Diagonal and CLS-key column forbidden. Empty outgoing rows use deterministic
highest allowed cosine edge, no labels/query-group dependence. This explicit
adaptation avoids the author's all-masked-row uniform-softmax issue.
Adaptive sample edges are q^T diag(r) k / sqrt8, finite -10000 learned-mask
logits as author, strict structural forbidden logits -inf. Finite learned mask
is an approximation, closed-edge mass/max score recorded; not an unbounded
scores guarantee. Dedicated CLS readout across layers vs feature mean is paired.
Final all-query block is used rather than author's last CLS-query optimization.

Same tensor allocation/initialization/FIT supervision for six modes per origin:
unmasked_mean, unmasked_readout, initial frozen_graph, learned_fixed_relation,
learned_graph, learned_graph_pc. Disabled tensors are not equal active capacity.
Last output head zero ensures initial Time exactT2, not identical hidden states.
All share .01 numeric reconstruction; optional two numeric-only PC steps
.2/(1+decoder Frobenius squared), no category/label reconstruction.

120 wholeFIT AdamW .001 decay .0001 updates, original-unit normalized MAE, clip2,
fixed architecture and radius-free grammar. Direct raw22 dual ignores NaN parent
slots. Time only lawful row-excluded ownFIT OOF outputoffset/residual; old Iron
exact. IDs physically disjoint. Owninner completes/checkpoints0/20/40/80/120,
selects checkpoint, freezes before blind outer. No querytruth in optimizer.
Initial mean/readout/frozen origins protected; ownfold Bayesian actual feedback
orders six unseen learned branches, not parameter/seed sweeps.
Actual V33 Time, V28 direct, strongest actual T2/forest controls required exact
before independent metric truth. Devfold reuse/related worlds/noise-floor
uncalibrated; finite exhaustion not learned stop. Identical replay terminals
not promoted as policy gains. No claimed official96.53 or submission candidate.
'''
(source/'METHOD.md').write_text(method,encoding='utf8');phase.mkdir()
for a,b in [(ROOT/'common.py','common.py'),(source/'model.py','relation_model.py'),
            (old/'snapshot/arithmetic_model.py','arithmetic_model.py'),
            (old/'snapshot/embedding_model.py','embedding_model.py'),
            (old/'snapshot/honest_model.py','honest_model.py'),(old/'launch.py','launch.py')]:
    shutil.copy2(a,phase/b)
for name in ('METHOD.md','PROPOSAL.md'):shutil.copy2(source/'METHOD.md',phase/name)
(phase/'test_relation.py').write_text((source/'test_relation.py').read_text().replace('from model import','from relation_model import'),encoding='utf8')
for name in ('test_arithmetic.py','test_embedding.py'):shutil.copy2(old/name,phase/name)
(phase/'run_checks.py').write_text((old/'run_checks.py').read_text().replace("('test_arithmetic','test_embedding')","('test_relation','test_arithmetic','test_embedding')"),encoding='utf8')
(phase/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='numerical_embedding':
        from embedding_model import create as factory
    elif config['method']=='arithmetic_attention':
        from arithmetic_model import create as factory
    elif config['method']=='relation_graph':
        from relation_model import create as factory
    else:raise ValueError('Frozen shared-graph grammar')
    return factory(config)
''',encoding='utf8')
(phase/'worker.py').write_text((old/'worker.py').read_text().replace("job['config']['method']=='arithmetic_attention'","job['config']['method'] in ('relation_graph','arithmetic_attention')"),encoding='utf8')
from model import recommended_configs
keep=['T_actual_T2','T_magnitude_time','T_magnitude_dual',
      'E_direct_learned_periodic_attention','E_direct_learned_periodic_attention_pc',
      'M_time_prompt_additive','M_time_prompt_product']
grammar=[dict(c) for c in read(old/'GRAMMAR.json') if c['id'] in keep]+recommended_configs()
if len(grammar)!=19:raise ValueError('Finite grammar identity')
for c in grammar:c['line']='relation_graph'
write(phase/'GRAMMAR.json',grammar)
initial=[c['id'] for c in grammar if c['method']!='relation_graph' or c['mechanism'] in ('unmasked_mean','unmasked_readout','frozen_graph')]
controller=(old/'controller.py').read_text()
controller=controller.replace("'arithmetic_attention',)", "'relation_graph',)")
controller=controller.replace("('arithmetic_attention',):","('relation_graph',):")
controller=controller.replace("[('arithmetic_attention','T_actual_T2')]","[('relation_graph','T_actual_T2')]")
controller=controller.replace("('arithmetic_attention','numerical_embedding')","('relation_graph','arithmetic_attention','numerical_embedding')")
for key,val in [('SOURCES',repr(['common.py','router.py','worker.py','embedding_model.py','arithmetic_model.py','relation_model.py','honest_model.py'])),('INITIAL',repr(initial))]:
    start=controller.index(key+'=');end=controller.index('\n',start);controller=controller[:start]+key+'='+val+controller[end:]
start=controller.index('    mechanisms=');end=controller.index('\n',start)
controller=controller[:start]+"    mechanisms=('direct','time','unmasked_mean','unmasked_readout','frozen_graph','learned_fixed_relation','learned_graph','pc','relation_graph')"+controller[end:]
controller=controller.replace('stop_after_feedback_wave=5','stop_after_feedback_wave=7')
controller=controller.replace('initial_fixed_dynamic_label_difference_and_input_only_origins_protected=True','initial_mean_readout_and_fixed_graph_origins_protected=True')
controller=controller.replace('for wave in (1,2,3,4):','for wave in (1,2,3,4,5,6):')
start=controller.index("            for name in ('E_direct_");end=controller.index('\n',start)
names=keep[3:]+[c['id'] for c in grammar if c['method']=='relation_graph']
controller=controller[:start]+"            for name in "+repr(tuple(names))+":"+controller[end:]
oldpairs="[('E_direct_learned_periodic_attention','embedding_origin_v28'),('E_direct_learned_periodic_attention_pc','embedding_origin_v28')]"
newpairs="[('E_direct_learned_periodic_attention','embedding_origin_v28'),('E_direct_learned_periodic_attention_pc','embedding_origin_v28'),('M_time_prompt_additive','arithmetic_origin_v33'),('M_time_prompt_product','arithmetic_origin_v33')]"
if oldpairs not in controller:raise ValueError('Exact historical full trajectory gate')
controller=controller.replace(oldpairs,newpairs)
controller=controller.replace('six_actual_V28_full_trajectories_exact=True,actual_induced_column_and_query_scaling_checks_passed=True',
    'six_actual_V28_full_trajectories_exact=True,six_actual_V33_full_trajectories_exact=True,actual_relation_graph_checks_passed=True')
(phase/'controller.py').write_text(controller,encoding='utf8')
write(phase/'DATA_MANIFEST.json',read(old/'DATA_MANIFEST.json'));write(phase/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(phase/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
p=read(ROOT/'RELATION_GRAPH_ORIGIN_PROPOSAL.json')
p.update(status='implemented_pending_actual_FIT_gate',source_written=True,engineering_checks_complete=True,
    engineering_checks=checks,source_sha256=sha(source/'model.py'),method=str(source/'METHOD.md'),training_started=False)
write(ROOT/'RELATION_GRAPH_ORIGIN_PROPOSAL.json',p)
print(dict(phase=str(phase),tests=checks['tests'],grammar=len(grammar),initial=len(initial),training_started=False))
