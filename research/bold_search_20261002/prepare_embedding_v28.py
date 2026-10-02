"""Prepare an independent numerical-embedding stage; no driver launched here."""
import shutil
from common import ROOT,read,write,sha

source=ROOT/'numerical_embedding_v28'
phase=ROOT/'embedding_origin_v28'
if phase.exists():raise FileExistsError('Never replace actual stage evidence')
prior=read(ROOT/'pair_origin_v27/FEEDBACK_REVIEW.json')
if not prior['root_interpretation_complete'] or not prior['all_checks_passed']:
    raise ValueError('Prior independent evidence missing')
method='''# Trainable numerical embedding V28

Borrow per-feature periodic-linear-ReLU from Gorishniy et al. Section3.3/3.4:
https://arxiv.org/html/2203.05556v4. This is a local, from-scratch adaptation,
not the author's benchmark reproduction and not a TabPFN pretrained model.

21 continuous official fields independently use four frequencies initialized
N(0,.1), cos/sin(2*pi*c_i*z_i), and field-specific projection into eight ReLU
coordinates. spout_no uses a FIT-only categorical vocabulary plus unknown code.
All affine statistics come from FIT. Existing fixed sin/cos and spline field
representations are acknowledged; they are not this learned frequency module.

Fixed vs learned periodic branches have identical initial tensors and function,
capacity and optimizer-update budget; only whether frequency is optimized
differs. Affine-ReLU is an additional simpler embedding control, with the same
backbone initialization but a different effective function class/active count.
Uncalled affine/attention/decoder parameters remain unused, not extra learning.

MLP flattens the 22 field tokens. Attention adds one two-head feature mixing
block. Attention and Attention-PC have identical initialization and FIT-only
feature reconstruction loss (.01); PC additionally updates 32-dimensional state
twice using a quadratic linear-decoder energy. The step uses a decoder-derived
Frobenius bound, .25/(1+||W||_F^2). No query target or query-fitted statistics.
State energy decrease is an engineering check, not evidence of generalization.

Raw22 independent dual models never read parent slots. Time residual branches
use actual lawful row-excluded FIT OOF T2 and same-FIT query T2 as fixed offsets,
never V12 in-sample or full-deployment weights. Old Iron remains exact. Original
unit MAE/FIT units, lr.002, decay1e-4,120 FIT full-batch updates; checkpoints
0/20/40/80/120 from own-inner only. No parameter/seed/sigma sweep. All graph/step
choices freeze before physical label-blind outer refit and pre-metric gate.

Actual S_time_uniform/S_direct_uniform V25 trajectories and actual T2/forest
controls are required exact. Codex reads curves and structural failures. A local
Bayesian feedback model orders remaining own-fold Attention/PC arms using real
inner results, not outer/official score/original689. Related historical replay,
finite grammar exhaustion, reused development folds and uncalibrated controller
noise-floor are explicit limitations. No arbitrary source self-research claim.
'''
(source/'METHOD.md').write_text(method,encoding='utf8')
phase.mkdir()
for name in ('common.py',):shutil.copy2(ROOT/name,phase/name)
shutil.copy2(source/'model.py',phase/'embedding_model.py')
shutil.copy2(ROOT/'sequential_origin_v25/snapshot/sequential_model.py',phase/'sequential_model.py')
shutil.copy2(ROOT/'pair_origin_v27/honest_model.py',phase/'honest_model.py')
shutil.copy2(ROOT/'pair_origin_v27/launch.py',phase/'launch.py')
shutil.copy2(source/'METHOD.md',phase/'METHOD.md')
shutil.copy2(source/'METHOD.md',phase/'PROPOSAL.md')
(phase/'test_embedding.py').write_text((source/'test_embedding.py').read_text(encoding='utf8').replace('from model import','from embedding_model import'),encoding='utf8')
(phase/'test_sequential.py').write_text((ROOT/'sequential_attention_v25/test_sequential.py').read_text(encoding='utf8').replace('from model import','from sequential_model import'),encoding='utf8')
checks=(ROOT/'pair_origin_v27/run_checks.py').read_text(encoding='utf8').replace("('test_pair','test_warm','test_sequential')","('test_embedding','test_sequential')")
(phase/'run_checks.py').write_text(checks,encoding='utf8')
(phase/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='sequential_attention':
        from sequential_model import create as factory
    elif config['method']=='numerical_embedding':
        from embedding_model import create as factory
    else: raise ValueError('Frozen finite numerical embedding grammar')
    return factory(config)
''',encoding='utf8')
worker=(ROOT/'pair_origin_v27/worker.py').read_text(encoding='utf8')
start=worker.index("            if job['config']['method'] in ('warm_t2','pair_warm'):")
end=worker.index('            selection =',start)
worker=worker[:start]+worker[end:]
(phase/'worker.py').write_text(worker,encoding='utf8')
import sys
sys.path.insert(0,str(phase))
from embedding_model import recommended_configs
grammar=[dict(c) for c in read(ROOT/'pair_origin_v27/GRAMMAR.json') if c['method'] in ('t2_control','honest_forest')]
grammar += [dict(c) for c in read(ROOT/'sequential_origin_v25/GRAMMAR.json') if c['id'] in ('S_time_uniform','S_direct_uniform')]
grammar += recommended_configs()
for c in grammar:c['line']='numerical_embedding'
write(phase/'GRAMMAR.json',grammar)
new_names=[c['id'] for c in grammar if c['method']=='numerical_embedding']
initial=['T_actual_T2','T_magnitude_time','T_magnitude_dual','S_time_uniform','S_direct_uniform']
initial += [c['id'] for c in grammar if c['method']=='numerical_embedding' and c['backbone']=='mlp']
controller=(ROOT/'pair_origin_v27/controller.py').read_text(encoding='utf8')
controller=controller.replace("SOURCES=['common.py','router.py','worker.py','warm_model.py','sequential_model.py','pair_model.py','honest_model.py']",
                              "SOURCES=['common.py','router.py','worker.py','sequential_model.py','embedding_model.py','honest_model.py']")
start=controller.index('INITIAL=');end=controller.index('\n',start)
controller=controller[:start]+'INITIAL='+repr(initial)+controller[end:]
start=controller.index("        for key in ('warm_inner'");end=controller.index('        plans[fold]',start)
controller=controller[:start]+controller[end:]
start=controller.index('def job(');end=controller.index('\n\ndef batch(',start)
controller=controller[:start]+'''def job(config,fold,stage,fixed=None):
    session=read(ROOT/'SESSION.json');plan=session['plans'][fold]
    jid=f'{stage}_{config["id"]}_{fold}'
    return dict(id=jid,config=config,fold=fold,stage=stage,fixed_steps=fixed,seed=session['seed'],
                sources=session['sources'],snapshot=session['snapshot'],data=plan[stage],
                data_sha256=plan[stage+'_sha256'],out=str(ROOT/'results'/jid))
'''+controller[end:]
controller=controller.replace("'pair_interpolation'","'numerical_embedding'")
controller=controller.replace("mechanisms=('direct','continue','expand','uniform','mixup','both','numerical_embedding')",
                              "mechanisms=('direct','time','affine','fixed_periodic','learned_periodic','mlp','attention','attention_pc','both','numerical_embedding')")
controller=controller.replace('for wave in (1,2):','for wave in (1,2,3,4):')
controller=controller.replace('stop_after_feedback_wave=3','stop_after_feedback_wave=5')
controller=controller.replace('initial_direct_origin_actual_raw_and_rank_uniform_controls_protected=True','initial_fixed_learned_and_affine_MLP_origins_protected=True')
controller=controller.replace("('N_continue','N_field_expand','S_direct_uniform','M_continue','M_field_expand','M_direct_uniform')",repr(tuple(['S_time_uniform','S_direct_uniform']+new_names)))
controller=controller.replace("data_key='warm_outer' if choice['config']['method'] in ('warm_t2','pair_warm') else 'outer'","data_key='outer'")
controller=controller.replace("('sequential_attention','pair_warm','pair_direct')","('sequential_attention','numerical_embedding')")
start=controller.index("        if choice['config']['method'] in ('warm_t2','pair_warm'):")
end=controller.index("        if choice['config']['method']=='t2_control'",start)
controller=controller[:start]+controller[end:]
controller=controller.replace("[('N_continue','function_origin_v12'),('N_field_expand','function_origin_v12'),('S_direct_uniform','sequential_origin_v25')]",
                              "[('S_time_uniform','sequential_origin_v25'),('S_direct_uniform','sequential_origin_v25')]")
controller=controller.replace("if name=='S_direct_uniform' and read(now/'STAGES.json')!=read(prior/'STAGES.json'):",
                              "if read(now/'STAGES.json')!=read(prior/'STAGES.json'):")
controller=controller.replace('nine_actual_ordinary_full_trajectories_exact=True','six_actual_V25_full_trajectories_exact=True')
controller=controller.replace('actual_endpoint_gradients_FIT_exposure_checked=True','actual_fixed_learned_initialization_FIT_exposure_checked=True')
if any(s in controller for s in ('warm_t2','pair_warm','pair_direct','N_continue','M_continue')):
    raise ValueError('Old source/mechanism reference retained')
(phase/'controller.py').write_text(controller,encoding='utf8')
priorplans=read(ROOT/'pair_origin_v27/DATA_MANIFEST.json')['plans']
write(phase/'DATA_MANIFEST.json',dict(plans={f:{k:v for k,v in p.items() if k in ('inner','outer','inner_sha256','outer_sha256')} for f,p in priorplans.items()},
      actual_row_excluded_FIT_and_same_FIT_query_teacher=True,parent_audit=str(ROOT/'T2_BASE_AUDIT.json'),parent_audit_sha256=sha(ROOT/'T2_BASE_AUDIT.json')))
write(phase/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(phase/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
proposal=read(ROOT/'NUMERICAL_EMBEDDING_ORIGIN_PROPOSAL.json')
proposal.update(status='implemented_pending_combined_engineering_and_actual_FIT_gate',source=str(source/'model.py'),source_sha256=sha(source/'model.py'))
write(ROOT/'NUMERICAL_EMBEDDING_ORIGIN_PROPOSAL.json',proposal)
print(dict(phase=str(phase),grammar=len(grammar),initial=len(initial),remaining=len(grammar)-len(initial),training_started=False))
