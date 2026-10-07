"""Prepare isolated learned-support retrieval sources, without launching training."""
import shutil
import sys
from common import ROOT,read,write,sha

source=ROOT/'learned_retrieval_v29';phase=ROOT/'retrieval_origin_v29';old=ROOT/'embedding_origin_v28'
if phase.exists():raise FileExistsError('Never replace stage evidence')
if not read(old/'FEEDBACK_REVIEW.json')['root_interpretation_complete']:raise ValueError('Prior review')
method='''# Learned-support retrieval V29

TabR-inspired shared label-free keys and squared-L2 retrieval, with reference
label embeddings plus a function of query-minus-reference keys. Primary source:
https://arxiv.org/pdf/2307.14338 Section3.2 eq4-5 and AppendixA.1/A.3;
https://github.com/yandex-research/tabular-dl-tabr/blob/main/bin/tabr.py.
This is a from-scratch local adaptation, no external weights or data.

Unlike the old raw-neighbor context models, dynamic top-k is over the entire
legal FIT memory in the current shared 16-D key space. Its indices are discrete,
not differentiated. Selected distances and values receive gradients. Fixed
support uses the same initial encoder and neighbors throughout training, while
current keys still determine weights. Label-only vs key-difference values start
from identical tensors; the difference module's last layer starts at zero.
Input-only has the same encoder/predictor, but unused retrieval modules are not
extra learning/capacity. Thirty-two neighbors, 32-D row state, lr.002,120 complete
FIT exposures, original-unit MAE normalized by FIT means; no parameter grid.

Each FIT row excludes its own actual memory ID both in optimization and FIT
metrics, including duplicate-feature rows. Memory is canonically sorted by ID
only to resolve exact distance ties, not to produce a temporal feature. Every
held-out ID is absent from the whole memory and upstream teacher FIT. Other FIT
labels are lawful training supervision; this is not the old episode-level
support-teacher honesty protocol. Memory labels must not affect key/search
inputs. FIT affine statistics and categorical vocabulary only; unknown category
sentinel, no query batch statistics. Full FIT memory is a private model artifact.

Raw22 independent dual never reads parent slots. Time uses lawful row-excluded
FIT OOF T2 offsets and same-FIT query teacher, no deployment weights in folds;
old Iron exact, zero delta actual T2. Only own-inner selects completed steps
0/20/40/80/120; fixed refit physically ignores selection. Hash/control gate before
separate outer metrics. Development folds reused, original689 not search reward.

Dynamic difference-PC is a protected feedback branch. The same pre-state FIT
feature reconstruction loss (.01) and initial tensors are used for its non-PC
control. Shared query/memory state is corrected twice through a linear decoder
energy with .25/(1+||W||_F^2); no query labels. Real energy reduction/neighbor
turnover is engineering evidence, not an official score or generalization proof.

Exact actual V28 direct Attention/PC plus strong T2/forest controls. Own-fold
Bayesian feedback orders unseen finite PC origins, not outer/official reward.
Observed-tree replay, correlated histories, finite exhaustion and uncalibrated
controller noise-floor disclosed; no full Dream-RSI/RRSI paper claim.
'''
(source/'METHOD.md').write_text(method,encoding='utf8');phase.mkdir()
for a,b in [(ROOT/'common.py','common.py'),(source/'model.py','retrieval_model.py'),
            (old/'snapshot/embedding_model.py','embedding_model.py'),(old/'honest_model.py','honest_model.py'),
            (old/'launch.py','launch.py')]:shutil.copy2(a,phase/b)
for name in ('METHOD.md','PROPOSAL.md'):shutil.copy2(source/'METHOD.md',phase/name)
(phase/'test_retrieval.py').write_text((source/'test_retrieval.py').read_text(encoding='utf8').replace('from model import','from retrieval_model import'),encoding='utf8')
shutil.copy2(old/'test_embedding.py',phase/'test_embedding.py')
(phase/'run_checks.py').write_text((old/'run_checks.py').read_text(encoding='utf8').replace("('test_embedding','test_sequential')","('test_retrieval','test_embedding')"),encoding='utf8')
(phase/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='numerical_embedding':
        from embedding_model import create as factory
    elif config['method']=='learned_retrieval':
        from retrieval_model import create as factory
    else:raise ValueError('Frozen finite retrieval grammar')
    return factory(config)
''',encoding='utf8')
worker=(old/'worker.py').read_text(encoding='utf8').replace("            model = create(job['config'])", "            model = create(job['config'])\n            if job['config']['method']=='learned_retrieval':model.bind_ids(data['fit_ids'],data['query_ids'])")
(phase/'worker.py').write_text(worker,encoding='utf8')
sys.path.insert(0,str(phase));from retrieval_model import recommended_configs
controls=[dict(c) for c in read(old/'GRAMMAR.json') if c['method'] in ('t2_control','honest_forest') or c['id'] in ('E_direct_learned_periodic_attention','E_direct_learned_periodic_attention_pc')]
grammar=controls+recommended_configs()
for c in grammar:c['line']='learned_retrieval'
write(phase/'GRAMMAR.json',grammar)
initial=[c['id'] for c in grammar if c['method']!='learned_retrieval' or c['mechanism']!='dynamic_difference_pc']
newnames=[c['id'] for c in grammar if c['method']=='learned_retrieval']
controller=(old/'controller.py').read_text(encoding='utf8')
start=controller.index('SOURCES=');end=controller.index('\n',start)
controller=controller[:start]+"SOURCES=['common.py','router.py','worker.py','embedding_model.py','retrieval_model.py','honest_model.py']"+controller[end:]
start=controller.index('INITIAL=');end=controller.index('\n',start)
controller=controller[:start]+'INITIAL='+repr(initial)+controller[end:]
controller=controller.replace("keys=('numerical_embedding',)","keys=('learned_retrieval',)")
controller=controller.replace("mechanisms=('direct','time','affine','fixed_periodic','learned_periodic','mlp','attention','attention_pc','both','numerical_embedding')", "mechanisms=('direct','time','input_only','fixed_label','dynamic_label','dynamic_difference','pc','both','learned_retrieval')")
controller=controller.replace("for line in ('numerical_embedding',)","for line in ('learned_retrieval',)")
controller=controller.replace("[('numerical_embedding','T_actual_T2')]","[('learned_retrieval','T_actual_T2')]")
controller=controller.replace('for wave in (1,2,3,4):','for wave in (1,2):').replace('stop_after_feedback_wave=5','stop_after_feedback_wave=3')
controller=controller.replace('initial_fixed_learned_and_affine_MLP_origins_protected=True','initial_fixed_dynamic_label_difference_and_input_only_origins_protected=True')
start=controller.index('            for name in (',controller.index('def freeze():'));end=controller.index(':\n',start)
controller=controller[:start]+'            for name in '+repr(tuple([c['id'] for c in controls if c['method']=='numerical_embedding']+newnames))+controller[end:]
controller=controller.replace("('sequential_attention','numerical_embedding')","('learned_retrieval','numerical_embedding')")
controller=controller.replace("[('S_time_uniform','sequential_origin_v25'),('S_direct_uniform','sequential_origin_v25')]", "[('E_direct_learned_periodic_attention','embedding_origin_v28'),('E_direct_learned_periodic_attention_pc','embedding_origin_v28')]")
controller=controller.replace('six_actual_V25_full_trajectories_exact=True','six_actual_V28_full_trajectories_exact=True').replace('actual_fixed_learned_initialization_FIT_exposure_checked=True','actual_fixed_dynamic_support_and_self_exclusion_checked=True')
if 'S_time_uniform' in controller or 'sequential_model' in controller:raise ValueError('Legacy mechanism retained')
(phase/'controller.py').write_text(controller,encoding='utf8')
write(phase/'DATA_MANIFEST.json',read(old/'DATA_MANIFEST.json'));write(phase/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(phase/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
proposal=read(ROOT/'LEARNED_SUPPORT_RETRIEVAL_ORIGIN_PROPOSAL.json');proposal.update(status='implemented_pending_engineering_and_actual_FIT_gate',source=str(source/'model.py'),source_sha256=sha(source/'model.py'),no_new_model_training_now=True)
write(ROOT/'LEARNED_SUPPORT_RETRIEVAL_ORIGIN_PROPOSAL.json',proposal)
print(dict(phase=str(phase),grammar=len(grammar),initial=len(initial),feedback_arms=len(grammar)-len(initial),training_started=False))
