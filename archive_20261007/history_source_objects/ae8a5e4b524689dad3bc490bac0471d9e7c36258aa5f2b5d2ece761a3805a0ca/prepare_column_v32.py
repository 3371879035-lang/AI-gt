"""Prepare hierarchical column compression, after source/homology and tiny tests."""
import sys,shutil,time,unittest
from common import ROOT,read,write,sha
source=ROOT/'column_compression_v32';phase=ROOT/'column_origin_v32';old=ROOT/'axial_origin_v30'
if phase.exists():raise FileExistsError('Preserve phase')
sys.path.insert(0,str(source));import test_column
start=time.monotonic();result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(test_column))
checks=dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),failures=len(result.failures),seconds=time.monotonic()-start)
write(source/'TESTS.json',checks)
if not result.wasSuccessful():raise ValueError('Engineering gate')
method='''# Independent column compression context V32

Primary author sources:
https://github.com/soda-inria/tabicl
https://github.com/soda-inria/nanotabicl
https://raw.githubusercontent.com/soda-inria/nanotabicl/main/model.py
https://arxiv.org/html/2602.11139v2 Section3 andAppendixA.1/A.2.
Independent small official-FIT-from-scratch adaptation, NOT released TabICLv2
weights or its broad synthetic prior pretraining, no benchmark-strength promise.

Numeric input21 fields uses overlapping groups(i,i+1,i+3 mod21), each linear3→32.
FIT mean/std only, category onehot with FIT vocabulary+unknown and separate32-D
token; category is not fabricated chronology. Learned22 field states, no row/ID
positions. Unlike author RoPE we use learned physical-field identity embeddings.
Support official labels projected32D into every support cell; query cells have
NO label injection. Two induced column blocks:8 learned latent vectors aggregate
only support cells per column and broadcast back to support/query separately.
Query cannot enter aggregation or update memory; this differs from V30 alternating
full grid attention and RBF/GP inducing FIT landmarks.

Then two per-row field attention blocks with2 learned CLS field tokens compress
each row into64D. Support labels are again injected into64-D row states. Two
separate ICL blocks update support from old support only, and query from that
same old support only; query never attends other query or becomes support.
Source-sized heads scaled to32/64D for CPU feasibility, not larger prior learning.

QASSMax formula: projected query times baseMLP(log support count) times
(1+tanh(gateMLP(queryhead))). Fixed 4heads, base/gate hidden64. Init base last
weights0,bias1 and gate last weights/bias0 ensures plain/length/query identical
initial function. This deliberately differs from author's random base init to
make a paired control. Base scaling may be signed (author formula), modulation
lies(0,2); no claim of an always-positive learned temperature.

Five mechanisms: rowonly, induced-column plain, length-scaled columns+ICL,
query-aware scaling and query-aware+PC. Every mechanism allocates identical
tensors; disabled modules are not extra active capacity. PC corrects21 numeric
states before support-label injection via same32→3 decoder and two gradient
steps .2/(1+Frobenius²), categorical/CLS/labels not targets. All have same .01
reconstruction objective; PC isn't extra supervision or fitting query targets.

320updates32FIT-query+up96disjointFIT-support episodes; FITquery y excluded from
support inputs. Whole FIT preprocessing and target units are ordinary supervised
training, not full episode-teacher honesty. Two pre-fixed FIT random panels for
inference. FITdiagnostic64querychunks exclude ENTIREchunk from every panel and
support update. Query-group invariance is algebraic; tiny batching changes can
have <=float32 numerical tolerance, save/load same-call must be exact.

Time output offset only lawful own-FIT rowexcludedOOF parent, initial zerohead
exactT2, oldIronexact. Supportlabels raw officialTime, not OOF residuals. Raw22
directdual ignores both NaNparent slots. Stored private FITmemory cannot publish.
AdamW.001/decay.0001/clip2 fixed; owninner0/80/160/320 selection before blindouter.
Four feedback waves order protected query-aware/PC origins by actual ownfold
inner Bayesian feedback; finite exhaustion is not learned stop. Only observed
history replay, related views/noise-floor uncalibrated/fullDreamRSI not claimed.
Strong actual T2/forest/V28 controls exact gate before any metrictruth.
Devfold reuse explicit, original689/official score not search reward.
'''
(source/'METHOD.md').write_text(method,encoding='utf8')
proposal=read(ROOT/'COLUMN_COMPRESSION_ORIGIN_PROPOSAL.json');proposal.update(status='implemented_pending_actual_FIT_gate',engineering_checks=checks,
    source_sha256=sha(source/'model.py'),not_external_pretrained_model=True,official_training_started=False)
write(ROOT/'COLUMN_COMPRESSION_ORIGIN_PROPOSAL.json',proposal)
phase.mkdir()
for a,b in [(ROOT/'common.py','common.py'),(source/'model.py','column_model.py'),(old/'snapshot/embedding_model.py','embedding_model.py'),(old/'honest_model.py','honest_model.py'),(old/'launch.py','launch.py')]:shutil.copy2(a,phase/b)
for name in ('METHOD.md','PROPOSAL.md'):shutil.copy2(source/'METHOD.md',phase/name)
(phase/'test_column.py').write_text((source/'test_column.py').read_text().replace('from model import','from column_model import'),encoding='utf8')
shutil.copy2(old/'test_embedding.py',phase/'test_embedding.py')
(phase/'run_checks.py').write_text((old/'run_checks.py').read_text().replace("('test_axial','test_embedding')","('test_column','test_embedding')"),encoding='utf8')
(phase/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='numerical_embedding':
        from embedding_model import create as factory
    elif config['method']=='column_compression':
        from column_model import create as factory
    else:raise ValueError('Frozen finite compressed-column grammar')
    return factory(config)
''',encoding='utf8')
(phase/'worker.py').write_text((old/'worker.py').read_text().replace("'axial_context'","'column_compression'"),encoding='utf8')
from model import recommended_configs
grammar=[dict(c) for c in read(old/'GRAMMAR.json') if c['method']!='axial_context']+recommended_configs()
for c in grammar:c['line']='column_compression'
write(phase/'GRAMMAR.json',grammar)
initial=[c['id'] for c in grammar if c['method']!='column_compression' or not c['mechanism'].startswith('query_scaling')]
newnames=[c['id'] for c in grammar if c['method']=='column_compression']
controller=(old/'controller.py').read_text().replace("'axial_context'","'column_compression'")
for key,value in [('SOURCES',"['common.py','router.py','worker.py','embedding_model.py','column_model.py','honest_model.py']"),('INITIAL',repr(initial))]:
    start=controller.index(key+'=');end=controller.index('\n',start);controller=controller[:start]+key+'='+value+controller[end:]
controller=controller.replace("'feature_only','alternating','alternating_thinking','pc'","'row_only','induced_column','length_scaling','query_scaling','pc'")
controller=controller.replace('stop_after_feedback_wave=3','stop_after_feedback_wave=5').replace('for wave in (1,2):','for wave in (1,2,3,4):')
start=controller.index("            for name in ('E_direct_");end=controller.index('\n',start)
controller=controller[:start]+"            for name in "+repr(tuple(['E_direct_learned_periodic_attention','E_direct_learned_periodic_attention_pc']+newnames))+":"+controller[end:]
controller=controller.replace('actual_alternating_thinking_support_mask_checks_passed=True','actual_induced_column_and_query_scaling_checks_passed=True')
if 'axial_model' in controller or 'A_time_' in controller:raise ValueError('Stale grammar')
(phase/'controller.py').write_text(controller,encoding='utf8')
write(phase/'DATA_MANIFEST.json',read(old/'DATA_MANIFEST.json'));write(phase/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(phase/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
print(dict(phase=str(phase),grammar=len(grammar),initial=len(initial),feedback_arms=len(grammar)-len(initial),training_started=False))
