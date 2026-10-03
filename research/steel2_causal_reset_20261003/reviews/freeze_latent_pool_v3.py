"""Root freeze of one fixed internal pair; no training or numerical imports."""
from pathlib import Path
import json, hashlib, shutil, datetime
R = Path(__file__).resolve().parents[1]
P = R / 'model_dream/latent_pool_runtime_fix_v3'
F = R / 'model_dream/frozen_latent_pool_4625761bb856'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v): Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
peer = read(R/'reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json')
if peer.get('blockers') != [] or not peer.get('approval','').startswith('PASS_BOUNDED_V3'): raise RuntimeError('Independent v3 review has unresolved blocker')
if sha(P/'adapter/run.py') != '4625761bb856e9ec1991e8176748f3be357b31be88d38680ce8b84d6ecb8a018': raise RuntimeError('Final helper drift')
manifest=read(P/'V3_REPAIR_MANIFEST.json')
for item in manifest['files']:
    if sha(P/item['path'])!=item['sha256']: raise RuntimeError('Manifest drift '+item['path'])
proof=read(P/'V2_BYTES_UNCHANGED_PROOF.json')
if proof['mismatches'] != [] and proof['mismatches'] != 0: raise RuntimeError('Old evidence altered')
v2=R/'model_dream/latent_pool_runtime_fix_v2'
for item in proof['bindings']:
    target=Path(item['path']).resolve()
    if not target.is_relative_to(v2.resolve()) or sha(target)!=item['before_sha256'] or item['same'] is not True: raise RuntimeError('V2 bytes altered '+str(target))
science={ 'source.py':'89733d92cf2ebcac9ff478f0209376c7e464e21d66e296aa32c63ecd45dfafc4',
 'adapter/main.py':'527e4d70bf5b7f051bf05654e6bf5f79a213f911043fa6a1d4cdcee0616c7500',
 'protocol.json':'481f97ec245f8f6ceb829ced2c4fcdd72508521e232614b7021bc8810f4eda85'}
for rel,h in science.items():
    if sha(P/rel)!=h: raise RuntimeError('Scientific recipe drift '+rel)
real=read(P/'adapter/EXECUTION_MUTEX_REAL_REPORT.json')
if real['count']!=5 or real['fits']!=0 or real['official_data_decodes']!=0 or real['helper_sha256']!=sha(P/'adapter/run.py'): raise RuntimeError('Mutex evidence scope')
testroot=Path(real['test_root']).resolve()
if not testroot.is_relative_to(R.resolve()): raise RuntimeError('Evidence outside own root')
for rel,h in real['evidence'].items():
    if sha(testroot/rel)!=h: raise RuntimeError('Real lock evidence drift '+rel)
audit=read(R/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json')
# The full root audit remains private; its zero-failure conclusion is bound here.
full=read(R/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json')
if full.get('failed') not in (0,[]) or full.get('check_count') != 4678: raise RuntimeError('Parent ancestry failure')
if F.exists(): raise RuntimeError('Existing frozen directory: inspect existing process/START; never overwrite')
F.mkdir()
names=['source.py','protocol.json','adapter/main.py','adapter/run.py','adapter/resource_guard.py',
 'adapter/cold_attempts.py','adapter/execution_mutex.py','adapter/EXECUTION_MUTEX_REAL_REPORT.json',
 'adapter/COLD_RECOVERY_MECHANICAL_REPORT.json','adapter/MECHANICAL_REPORT.json','adapter/SYNTHETIC_REPORT.json',
 'adapter/test_execution_mutex_real.py','adapter/test_mechanical.py','adapter/test_cold_recovery_mechanical.py',
 'adapter/test_engineering.py']
for name in names:
    target=F/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(P/name,target)
sources={n:sha(F/n) for n in names}
inputs=['data/dataset.npz','data/protocol.json','data/parents_w07/dev0/predictions.npz',
 'data/parents_w07/dev0/metadata.json','worker_template.py','service_objective/teacher_adapter.py']
meta=read(R/'data/parents_w07/dev0/metadata.json')
gate=dict(status='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 helper_sha256=sha(F/'adapter/run.py'),source_files=sources,input_bindings={n:sha(R/n) for n in inputs},
 parent_recipe_hash=meta['parent_recipe_hash'],root_verified_fit_parent_row_excluded=True,root_verified_query_parent_excluded=True,
 root_parent_full_audit_sha256=sha(R/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json'),
 root_parent_compact_sha256=sha(R/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json'),
 independent_v3_review_sha256=sha(R/'reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json'),
 astra_audit_sha256=sha(R/'reviews/ASTRA_ULTRA_LATENT_POOL_AUDIT.json'),
 budget=dict(fold='dev0',selection_calls=2,own_refit_calls=2,total_calls=4,epoch_cap=720,optimizer_update_cap=23040,no_automatic_fit_retry=True),
 scientific_scope='One fixed internal paired pilot, all dev previously reused; no outer targets decoded/scored; no official gain claim',
 limitations=['Affine label embedding retains one weighted label mean plus geometry; not 48 independent label statistics',
 'Older joint-PC already had post-pool nonlinear updates; novelty is only this exact decoder placement graph',
 'Fit origins use excluded smaller parents; query serving origins use larger fit parents; residual-target shift remains unresolved',
 'Kernel mutex tested in real stdlib child lifecycle; full numerical cold path not yet executed',
 'Fixed-probe reversal is output reliance only and not literal whole-pipeline LOO or accuracy certificate'],
 publication_private=['all model checkpoints/support labels/predictions/actual coefficients/explicit row indices'])
put(F/'adapter/ROOT_GATE.json',gate)
review=dict(status='ROOT_REVIEWED_V3_SINGLE_PAIR_FROZEN_NOT_YET_LAUNCHED',time=gate['time'],
 frozen_relative=str(F.relative_to(R)),source_files=sources,input_bindings=gate['input_bindings'],
 root_gate_sha256=sha(F/'adapter/ROOT_GATE.json'),read_all_final_helper=True,read_execution_mutex_and_real_test=True,
 old_versions_unchanged=True,science_unchanged=True,new_actual_fits=0,independent_blockers=0,
 scientific_scope=gate['scientific_scope'],limits=gate['limitations'])
put(R/'reviews/LATENT_POOL_V3_ROOT_FREEZE_REVIEW.json',review)
print(json.dumps(dict(status=review['status'],frozen=str(F),gate_sha256=review['root_gate_sha256']),ensure_ascii=False))
