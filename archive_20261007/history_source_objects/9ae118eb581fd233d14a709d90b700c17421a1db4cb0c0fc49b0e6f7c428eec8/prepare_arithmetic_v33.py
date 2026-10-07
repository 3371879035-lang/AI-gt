"""Prepare an independently allocated finite arithmetic function-class search."""
import sys,shutil,time,unittest
from common import ROOT,read,write,sha
source=ROOT/'arithmetic_attention_v33';phase=ROOT/'arithmetic_origin_v33';old=ROOT/'column_origin_v32'
if phase.exists():raise FileExistsError('Never overwrite an existing phase')
sys.path.insert(0,str(source));import test_arithmetic
start=time.monotonic();r=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(test_arithmetic))
checks=dict(passed=r.wasSuccessful(),tests=r.testsRun,errors=len(r.errors),failures=len(r.failures),seconds=time.monotonic()-start)
write(source/'TESTS.json',checks)
if not r.wasSuccessful():raise ValueError('Independent tiny algebra/isolation gate')
method='''# Independent arithmetic feature attention V33

Primary author sources: https://github.com/aigc-apps/AMFormer
https://arxiv.org/html/2402.02334v1 Sections4.1eq2-4 and4.2.
https://raw.githubusercontent.com/aigc-apps/AMFormer/main/models/AM_Former.py
https://raw.githubusercontent.com/aigc-apps/AMFormer/main/models/Attention/blocks.py
This is an independent fixed small regression adaptation, not authors' complete
code or a replication of their benchmark performance. No outside weights/data.

21 numerical FIT-standardized fields have distinct affine32D embeddings; one
category token has FITonehot+unknown. Two arithmetic blocks each have two full
allocated streams. Same-allocation two-additive vs additive+product isolates
arithmetic, data-dependent vs learned22prompt queries isolates query source.
Each stream32D,4heads,perquery top3 logits masked then softmax. Product branch
uses log(1+ReLU(normalized embeddings)), learned q/k/v and exp of aggregated
projected logvalues clipped to[-12,12]. This is explicitly the author's +1
variant, not silently paper epsilon. Linear projection can make exponents signed;
it is not a bare product of untransformed physical raw fields. Saturation is
reported. Author's grouped gather convolution is replaced by paper-style masked
weighted aggregation, and author GLOBAL batch min/max before exp is not adopted.
Bound is fixed per element, no dependence on other inference query rows.

Vertical candidate concat22+22 followed by learned44->22 token-dimension fusion,
residual and pre-normalized64D FFN/GELU. Final tokenmean and32->64->1/2 head,
lastlinear zero ensures all paired initial functions equal and Time exactT2.
Same tensors are allocated for every mode; disabled modules not active capacity.
Optional numeric-only32->1 decoder,2 PC gradientsteps .2/(1+Frobenius²). All
modes share .01 reconstruction objective, categories not reconstruction targets.
No FIT-memory retrieval, crossquery attention or synthetic foundation prior.

120 fullFIT updates, AdamW.001/decay.0001/clip2 fixed. MAE in original target units
normalized by FIT means, raw22 directdual never reads both NaNparent slots.
Time uses lawful ownFIT row-excluded OOF only as outputoffset and target residual;
oldIronexact. Official FIT-only stats/categories/initialization, actual FIT/query
IDs disjoint. owninner selects completed0/20/40/80/120 then freezes graph/epoch
before label-blind outer. Test/outertruth physically absent from worker/model.

Five mechanisms per origin: data_additive,data_product,prompt_additive,
prompt_product,prompt_product_pc. Initial data/add/product and promptadd are
protected; ownfold real Bayesian feedback orders four unseen promptproduct/PC
arms in four finite waves, not a fixed parameter/seed grid. Exact actual oldV28
neural/T2/forest controls and blind outputhash gate before metrictruth.
Finite grammar/reused devfolds/related replay worlds/noise floor uncalibrated;
same replay terminals never advertised as improved search policy. No full
DreamRSI/RRSI arbitrary-source self-research or96.53 result claimed.
V32 fullrefit completed but independent trajectory audit remains in progress,
so new source is not an audit-certified replacement or a submission candidate.
'''
(source/'METHOD.md').write_text(method,encoding='utf8')
phase.mkdir()
for a,b in [(ROOT/'common.py','common.py'),(source/'model.py','arithmetic_model.py'),(old/'snapshot/embedding_model.py','embedding_model.py'),(old/'honest_model.py','honest_model.py'),(old/'launch.py','launch.py')]:shutil.copy2(a,phase/b)
for name in ('METHOD.md','PROPOSAL.md'):shutil.copy2(source/'METHOD.md',phase/name)
(phase/'test_arithmetic.py').write_text((source/'test_arithmetic.py').read_text().replace('from model import','from arithmetic_model import'),encoding='utf8')
shutil.copy2(old/'test_embedding.py',phase/'test_embedding.py')
(phase/'run_checks.py').write_text((old/'run_checks.py').read_text().replace("('test_column','test_embedding')","('test_arithmetic','test_embedding')"),encoding='utf8')
(phase/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='numerical_embedding':
        from embedding_model import create as factory
    elif config['method']=='arithmetic_attention':
        from arithmetic_model import create as factory
    else:raise ValueError('Frozen arithmetic grammar')
    return factory(config)
''',encoding='utf8')
(phase/'worker.py').write_text((old/'worker.py').read_text().replace("'column_compression'","'arithmetic_attention'"),encoding='utf8')
from model import recommended_configs
grammar=[dict(c) for c in read(old/'GRAMMAR.json') if c['method']!='column_compression']+recommended_configs()
for c in grammar:c['line']='arithmetic_attention'
write(phase/'GRAMMAR.json',grammar)
initial=[c['id'] for c in grammar if c['method']!='arithmetic_attention' or c['mechanism'] not in ('prompt_product','prompt_product_pc')]
newnames=[c['id'] for c in grammar if c['method']=='arithmetic_attention']
controller=(old/'controller.py').read_text().replace("'column_compression'","'arithmetic_attention'")
for key,value in [('SOURCES',"['common.py','router.py','worker.py','embedding_model.py','arithmetic_model.py','honest_model.py']"),('INITIAL',repr(initial))]:
    start=controller.index(key+'=');end=controller.index('\n',start);controller=controller[:start]+key+'='+value+controller[end:]
controller=controller.replace("'row_only','induced_column','length_scaling','query_scaling','pc'","'data_additive','data_product','prompt_additive','prompt_product','pc'")
start=controller.index("            for name in ('E_direct_");end=controller.index('\n',start)
controller=controller[:start]+"            for name in "+repr(tuple(['E_direct_learned_periodic_attention','E_direct_learned_periodic_attention_pc']+newnames))+":"+controller[end:]
if 'column_model' in controller or 'C_time_' in controller:raise ValueError('Old branches retained')
(phase/'controller.py').write_text(controller,encoding='utf8')
write(phase/'DATA_MANIFEST.json',read(old/'DATA_MANIFEST.json'));write(phase/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(phase/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
p=read(ROOT/'ARITHMETIC_INTERACTION_ORIGIN_PROPOSAL.json')
p.update(status='implemented_pending_actual_FIT_gate',source_written=True,engineering_checks_complete=True,
    engineering_checks=checks,source_sha256=sha(source/'model.py'),method=str(source/'METHOD.md'),training_started=False,
    finite_modes=['data_additive','data_product','prompt_additive','prompt_product','prompt_product_pc'],
    pre_official_training_repair='Standalone test import path repaired before official data/freeze; no model-effect evidence affected.')
write(ROOT/'ARITHMETIC_INTERACTION_ORIGIN_PROPOSAL.json',p)
print(dict(phase=str(phase),tiny_checks=checks['tests'],grammar=len(grammar),initial=len(initial),training_started=False))
