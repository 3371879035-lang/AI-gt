"""Build a new immutable phase after measured negative first-phase feedback."""
import shutil
from pathlib import Path
from common import ROOT, read, write

DEST = ROOT/'next_mechanisms_v2'
if DEST.exists():
    raise FileExistsError('New phase already exists; inspect rather than overwrite')
DEST.mkdir()
for name in ['common.py','worker.py','legacy_kernel.py','robust_kernel_model.py',
             'test_robust_kernel.py','launch.py','run_checks.py']:
    shutil.copy2(ROOT/name,DEST/name)
for directory,names in [
    ('grownet_v2',['grownet_model.py','test_grownet.py']),
    ('crossfit_metric_v2',['rfm_model.py','test_rfm.py'])]:
    for name in names:
        shutil.copy2(ROOT/directory/name,DEST/name)
    shutil.copy2(ROOT/directory/'METHOD.md',DEST/(directory.upper()+'_METHOD.md'))

(DEST/'router.py').write_text('''def create(config):
    if config['line']=='grownet':
        from grownet_model import create as factory
    elif config['line']=='rfm_crossfit':
        from rfm_model import create as factory
    elif config['line']=='decoded_kernel':
        from robust_kernel_model import create as factory
    else:
        raise ValueError('Unknown frozen mechanism')
    return factory(config)
''',encoding='utf-8')
checks=(DEST/'run_checks.py').read_text(encoding='utf-8')
checks=checks.replace("('test_tabm','test_rfm','test_robust_kernel')",
                      "('test_grownet','test_rfm','test_robust_kernel')")
(DEST/'run_checks.py').write_text(checks,encoding='utf-8')

source=(ROOT/'controller.py').read_text(encoding='utf-8')
replacements={
    "OLD=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5'":
    "OLD=ROOT.parents[1]/'aggressive_origin_20261002/joint_kernel_v5'\nFIRST=ROOT.parent",
    "'tabm_model.py'":"'grownet_model.py'",
    "INITIAL=['M_single','M_shared','F_fixed','F_full','K_gaussian','K_student']":
    "INITIAL=['G_gp_base','G_gp_stagewise','C_diagonal_old','C_crossfit_diagonal','K_gaussian','K_wmape']",
    "keys=('tabm','rfm','robust_kernel')":
    "keys=('grownet','rfm_crossfit','decoded_kernel')",
    "mechanisms=('piecewise','joint','diagonal','full','student','wmape','time_only')":
    "mechanisms=('corrective','wmape','crossfit','per_target','diagonal','full','gp')",
    "('tabm','rfm','robust_kernel')":"('grownet','rfm_crossfit','decoded_kernel')",
    "[('tabm','M_single'),('rfm','F_fixed'),('robust_kernel','K_gaussian')]":
    "[('grownet','G_gp_stagewise'),('rfm_crossfit','C_diagonal_old'),('decoded_kernel','K_gaussian')]",
    "frozen=read(ROOT/'OUTER_FREEZE.json');rows=[];control_ok=[]":
    "frozen=read(ROOT/'OUTER_FREEZE.json');rows=[];control_ok=[];rfm_ok=[]",
    "    if len(control_ok)!=3 or not all(control_ok):":
    "        if choice['config']['id']=='C_diagonal_old' and choice['role']=='control':\n"
    "            archived=dict(np.load(FIRST/'results'/f'outer_F_diagonal_{fold}'/'prediction.npz',allow_pickle=False))\n"
    "            rfm_ok.append(np.array_equal(prediction['prediction'],archived['prediction']))\n"
    "    if len(rfm_ok)!=3 or not all(rfm_ok):\n"
    "        raise ValueError('Stronger actual historical diagonal RFM control failed exact reproduction')\n"
    "    if len(control_ok)!=3 or not all(control_ok):",
    "gaussian_historical_controls_byte_exact=True,reused_development_folds=True":
    "gaussian_historical_controls_byte_exact=True,diagonal_RFM_historical_controls_byte_exact=True,reused_development_folds=True",
}
for old,new in replacements.items():
    if old not in source:
        raise ValueError('Missing exact controller edit anchor: '+old)
    source=source.replace(old,new)
# GP stage0 is an actual, separately fitted starting-function comparator.
source=source.replace("    write(ROOT/'OUTER_FREEZE.json',dict(selected=selected,",
    "        base=next(record for record in records if record['config']['id']=='G_gp_base')\n"
    "        selected.append(dict(fold=fold,line='grownet',role='starting_function',source_job=base['id'],config=base['config'],steps=base['steps']))\n"
    "    write(ROOT/'OUTER_FREEZE.json',dict(selected=selected,")
(DEST/'controller.py').write_text(source,encoding='utf-8')

grammar=[]
grow=dict(line='grownet',base='gp',width=32,weak_epochs=35,corrective_epochs=12,
          max_stages=5,batch_size=128,base_steps=100,shrinkage=.35)
for name,opts in [
    ('G_gp_base',dict(max_stages=0,corrective=False)),
    ('G_gp_stagewise',dict(corrective=False)),
    ('G_gp_corrective',dict(corrective=True,corrective_loss='latent_mse')),
    ('G_gp_corrective_wmape',dict(corrective=True,corrective_loss='wmape'))]:
    grammar.append(dict(grow,id=name,**opts) if 'max_stages' not in opts else dict(grow|opts,id=name))
rfm=dict(line='rfm_crossfit',kernel='laplace',iterations=5)
for name,opts in [
    ('C_diagonal_old',dict(mode='diagonal',crossfit=False)),
    ('C_crossfit_diagonal',dict(mode='diagonal',crossfit=True,metric_scope='shared')),
    ('C_crossfit_full',dict(mode='full',crossfit=True,metric_scope='shared')),
    ('C_crossfit_taskwise',dict(mode='full',crossfit=True,metric_scope='per_target'))]:
    grammar.append(dict(rfm,id=name,**opts))
kernel=dict(line='decoded_kernel',kernel='imq',order=2,coupling='learned',max_steps=100)
grammar.extend([dict(kernel,id='K_gaussian',method='gaussian_control'),
                dict(kernel,id='K_wmape',method='wmape_decode')])
write(DEST/'GRAMMAR.json',grammar)
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text('''# New mechanisms from actual first-phase negative evidence

First phase completed 27 inner measurements and 15 distinct blind outer refits. TabM's own-control improvement did not transfer above matched T2; later training increased training fit while selection worsened. RFM improved its weaker fixed control but remained below T2, and full AGOP often fell back to the initial geometry. Student-t variants did not beat the actual Gaussian joint kernel.

1. GrowNet-inspired functional growth starts from the actual FIT GP and learns successive shallow representations, then tests global corrective optimization of previously learned functions. Stage0 and actual stagewise parents are retained. Fixed means growth stages, not epoch; all per-stage periods are frozen.
2. Cross-fitted RFM learns geometry from gradients at rows unseen by three independently trained support teachers. Teacher normalization, means and recursive geometry exclude held labels. Shared and task-specific geometry are genuinely different alternatives; the stronger historical F_diagonal is the exact control.
3. Original-unit decoded WMAPE kernel supervision is still unmeasured. Test it once against the exact Gaussian parent; no repeated Student-t/ridge/seed sweep.

Each fold's Bayesian controller absorbs only its own actual inner results and selects one previously unmeasured GrowNet/RFM branch. This is a bounded grammar and one feedback generation, not complete Dream-RSI/RRSI or arbitrary source-code self-research. Outer graph/stage/iteration is frozen before label-blind refits. Reused development folds are diagnostic, official scores never reward. Original 689 confirmation is excluded. New deployable candidates require actual full training, 322-row export and independent frozen-model reproduction.
''',encoding='utf-8')
publisher=(ROOT/'publish.py').read_text(encoding='utf-8')
publisher=publisher.replace('REPO=ROOT.parents[1]','REPO=ROOT.parents[2]')
publisher=publisher.replace('Record three from-scratch structural research lines for October 2',
                            'Add feedback-driven functional growth and cross-fitted metric learning')
publisher=publisher.replace('Add shared-member TabM-inspired learning, gradient-metric RFM, and robust joint functional kernels.',
                            'Add shallow functional growth, full corrective optimization, held-support gradient metric learning, and original-unit supervision.')
(DEST/'publish.py').write_text(publisher,encoding='utf-8')
print(str(DEST))
