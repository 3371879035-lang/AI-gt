"""Prepare alternating context origins; no training or external checkpoint download."""
import shutil,sys
from common import ROOT,read,write,sha
source=ROOT/'axial_context_v30';phase=ROOT/'axial_origin_v30';old=ROOT/'retrieval_origin_v29'
if phase.exists():raise FileExistsError('Preserve existing phase')
if not read(source/'TESTS.json')['passed']:raise ValueError('Source engineering tests')
method='''# Alternating table context V30

Primary TabPFN-2.5 model report, Section3 Architecture:
https://arxiv.org/html/2511.08667v2
https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/architectures/tabpfn_v2_5.py
Author report describes feature/sample alternating attention, groups of3,
MLP regression encoders and learned thinking rows. This is an independent,
small local adaptation trained from scratch on official FIT labels. It is NOT
TabPFN-2.5 inference, its released weights, its broad synthetic-prior pretraining,
or an expected reproduction of its benchmark strength.

Seven groups of3 continuous fields, a categorical field token and a masked
target token use32-D states. Two distinct blocks alternate feature attention
inside rows and row attention within feature groups. Support/thinking states
attend only support/thinking; each query attends that context and itself, never
other queries. No row-position embeddings; actual IDs only exclude/verify roles.
Four learned thinking rows are latent parameters, not extra labeled samples.
Feature-only vs alternating, alternating vs thinking, and thinking vs thinking-PC
are paired mechanisms. All allocate identical tensors and use identical actual
FIT episode sequences and budgets, but disabled modules are not extra active
capacity. PC changes the initial latent function, not tensors or auxiliary loss.

The PC branch corrects numerical token states twice with a shared32-to3 linear
decoder and .2/(1+Frobenius^2) step; categorical/label/thinking tokens are not
reconstruction targets. All controls share FIT reconstruction weight.01.

Each320-update optimizer run samples32 distinct FIT query rows and up to96
disjoint FIT support rows. Only those support official targets enter input.
FIT normalization uses the entire FIT partition, including its target means;
this is ordinary supervised parameter training, not end-to-end episode-teacher
honesty or a foundation-model pretraining claim. Context targets are centered
raw official Time/dual values, never support OOF residuals or teacher channels.
Time uses lawful row-excluded FIT OOF only as each query's output offset; direct
uses raw22 and physically ignores both parent slots. Held-out IDs are absent
from all memory and upstream teacher FIT. Old Iron exact; zero Time exact T2.

Inference averages2 pre-fixed FIT-only random support panels of up to96 rows;
all held-out queries use the same panels independent of query group/ordering.
FIT diagnostics use canonical64-query chunks and exclude ALL chunk IDs from
both panels and every support-state update. They are supervised FIT diagnostics,
not independent validation. Context size is fixed across train/inference and
does not claim to expose the entire2754-row deployment table in each pass.

AdamW lr.001/decay.0001, original-unit normalized MAE, no parameter grid.
Own-inner selects completed0/80/160/320 updates only, before blind outer refit.
No outer target is supplied to worker/model/optimizer. Raw22 input-only/direct
and actual V28 neural plus actual strongest T2/forest controls remain measured.
Development folds reused; original689/official scores not search rewards.

Codex diagnoses mechanisms; the finite Bayesian surrogate absorbs actual own-fold
inner feedback to order the two protected PC origins. Observed-tree replay only;
finite exhaustion is not a learned stopping policy. Related histories and
uncalibrated controller noise-floor remain limitations. Not full Dream-RSI/RRSI.
'''
(source/'METHOD.md').write_text(method,encoding='utf8')
proposal=dict(status='implemented_pending_actual_FIT_gate',human_steering='Retain TabPFN-like Transformer mechanisms and search author GitHub implementations.',
    prior_measured_source=str(old/'REPORT.json'),prior_root_full_audit_pending=not (old/'AUDIT_COMPLETED.json').exists(),
    evidence=dict(V29_inner_completed=45,V29_blind_completed=41,V29_winner_mean_delta_vs_actual_strong=read(old/'REPORT.json')['aggregates'][0]['mean_delta_vs_actual_previous_winner'],
       qualification='Actual frozen results/control gate complete; full independent trajectory audit is running, no promotion.'),
    primary_sources=['https://arxiv.org/html/2511.08667v2','https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/architectures/tabpfn_v2_5.py'],
    homology=dict(existing_row_transformer=str(ROOT.parent/'context_dream_20261001/context_model.py'),
      existing_local_feature_then_row_encoder=str(ROOT.parent/'evening_dream_20261001/joint_row_context_v18/local_context_model.py'),
      existing_shared_key_retrieval=str(old/'snapshot/retrieval_model.py'),
      difference='Actual per-feature cell-grid support states alternate row and feature attention; support labels propagate between fields across successive blocks; extra learned latent rows can participate. Existing local models encode each row first then one label-innovation attention, or one row Transformer.'),
    not_full_released_model=True,no_external_data_or_weights=True,no_expected_official_score=96.53,
    next_gate='16 source tests passed; isolated combined tests and six actual FIT paired origins required before freeze.',
    source_sha256=sha(source/'model.py'))
write(ROOT/'AXIAL_CONTEXT_ORIGIN_PROPOSAL.json',proposal)
phase.mkdir()
for a,b in [(ROOT/'common.py','common.py'),(source/'model.py','axial_model.py'),(old/'snapshot/embedding_model.py','embedding_model.py'),
    (old/'honest_model.py','honest_model.py'),(old/'launch.py','launch.py')]:shutil.copy2(a,phase/b)
for name in ('METHOD.md','PROPOSAL.md'):shutil.copy2(source/'METHOD.md',phase/name)
(phase/'test_axial.py').write_text((source/'test_axial.py').read_text().replace('from model import','from axial_model import'),encoding='utf8')
shutil.copy2(old/'test_embedding.py',phase/'test_embedding.py')
(phase/'run_checks.py').write_text((old/'run_checks.py').read_text().replace("('test_retrieval','test_embedding')","('test_axial','test_embedding')"),encoding='utf8')
(phase/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='numerical_embedding':
        from embedding_model import create as factory
    elif config['method']=='axial_context':
        from axial_model import create as factory
    else:raise ValueError('Frozen finite axial grammar')
    return factory(config)
''',encoding='utf8')
worker=(old/'worker.py').read_text().replace("config']['method']=='learned_retrieval'","config']['method']=='axial_context'")
(phase/'worker.py').write_text(worker,encoding='utf8')
sys.path.insert(0,str(phase));from axial_model import recommended_configs
controls=[dict(c) for c in read(old/'GRAMMAR.json') if c['method']!='learned_retrieval'];grammar=controls+recommended_configs()
for c in grammar:c['line']='axial_context'
write(phase/'GRAMMAR.json',grammar)
initial=[c['id'] for c in grammar if c['method']!='axial_context' or c['mechanism']!='alternating_thinking_pc']
newnames=[c['id'] for c in grammar if c['method']=='axial_context']
controller=(old/'controller.py').read_text()
for key,value in [('SOURCES',"['common.py','router.py','worker.py','embedding_model.py','axial_model.py','honest_model.py']"),('INITIAL',repr(initial))]:
    start=controller.index(key+'=');end=controller.index('\n',start);controller=controller[:start]+key+'='+value+controller[end:]
controller=controller.replace("'learned_retrieval'","'axial_context'").replace("'fixed_label','dynamic_label','dynamic_difference','pc'","'feature_only','alternating','alternating_thinking','pc'")
start=controller.index("            for name in ('E_direct_");end=controller.index('\n',start)
controller=controller[:start]+"            for name in "+repr(tuple(['E_direct_learned_periodic_attention','E_direct_learned_periodic_attention_pc']+newnames))+":"+controller[end:]
controller=controller.replace('actual_fixed_dynamic_support_and_self_exclusion_checked=True','actual_alternating_thinking_support_mask_checks_passed=True')
if 'retrieval_model' in controller or 'R_time_fixed' in controller:raise ValueError('Legacy branch retained')
(phase/'controller.py').write_text(controller,encoding='utf8')
write(phase/'DATA_MANIFEST.json',read(old/'DATA_MANIFEST.json'));write(phase/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(phase/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
print(dict(phase=str(phase),grammar=len(grammar),initial=len(initial),feedback_arms=len(grammar)-len(initial),training_started=False))
