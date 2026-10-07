"""Prepare the next independent phase only after all three source checks pass."""
import importlib.util
import shutil
from common import ROOT,read,write,sha

DEST=ROOT/'function_space_v3'
if DEST.exists():
    raise FileExistsError('Existing phase must be inspected, never overwritten')
descriptions=[('field_graph','structured_fields_v3','field_model','test_field'),
              ('anova_kernel','anova_kernel_v3','anova_model','test_anova'),
              ('tangent_function','tangent_function_v3','tangent_model','test_tangent')]
grammar=[];initial=[];controls={};source_files=[]
for line,directory,module,test in descriptions:
    folder=ROOT/directory
    gate=read(folder/'READY.json')
    if not gate['passed']:
        raise ValueError('Actual engineering gate absent/failed: '+directory)
    if sha(folder/'model.py')!=gate['source_sha256']:
        raise ValueError('Source changed after actual test gate: '+directory)
    spec=importlib.util.spec_from_file_location(module,folder/'model.py')
    loaded=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    choices=loaded.recommended_configs()
    if len(choices)<3 or len({c['id'] for c in choices})!=len(choices):
        raise ValueError('Need distinct structural alternatives with real parents')
    for cfg in choices:
        cfg['line']=line
    grammar.extend(choices);initial.extend(c['id'] for c in choices[:2])
    controls[line]=choices[0]['id']
    source_files.append(module+'.py')

DEST.mkdir()
for name in ['common.py','worker.py','legacy_kernel.py','launch.py','run_checks.py']:
    shutil.copy2(ROOT/name,DEST/name)
for line,directory,module,test in descriptions:
    shutil.copy2(ROOT/directory/'model.py',DEST/(module+'.py'))
    content=(ROOT/directory/'test_model.py').read_text(encoding='utf-8')
    content=content.replace('from model import','from '+module+' import')
    content=content.replace('import model\n','import '+module+' as model\n')
    (DEST/(test+'.py')).write_text(content,encoding='utf-8')
    shutil.copy2(ROOT/directory/'METHOD.md',DEST/(directory.upper()+'_METHOD.md'))
    shutil.copy2(ROOT/directory/'READY.json',DEST/(directory.upper()+'_READY.json'))
router='def create(config):\n'
for index,(line,directory,module,test) in enumerate(descriptions):
    router+=('    if ' if index==0 else '    elif ')+"config['line']=="+repr(line)+':\n'
    router+='        from '+module+' import create as factory\n'
router+="    else:\n        raise ValueError('Unknown frozen structural line')\n    return factory(config)\n"
(DEST/'router.py').write_text(router,encoding='utf-8')
checks=(DEST/'run_checks.py').read_text(encoding='utf-8').replace(
    "('test_tabm','test_rfm','test_robust_kernel')",repr(tuple(d[3] for d in descriptions)))
(DEST/'run_checks.py').write_text(checks,encoding='utf-8')
source=(ROOT/'controller.py').read_text(encoding='utf-8')
anchors={
 "OLD=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5'":
 "OLD=ROOT.parents[1]/'aggressive_origin_20261002/joint_kernel_v5'\nSECOND=ROOT.parent/'next_mechanisms_v2'\nCONTROLS="+repr(controls),
 "SOURCES=['common.py','router.py','worker.py','legacy_kernel.py','tabm_model.py','rfm_model.py','robust_kernel_model.py']":
 "SOURCES="+repr(['common.py','router.py','worker.py','legacy_kernel.py']+source_files),
 "INITIAL=['M_single','M_shared','F_fixed','F_full','K_gaussian','K_student']":"INITIAL="+repr(initial),
 "keys=('tabm','rfm','robust_kernel')":"keys="+repr(tuple(d[0] for d in descriptions)),
 "mechanisms=('piecewise','joint','diagonal','full','student','wmape','time_only')":
 "mechanisms=('additive','attention','pair','conditioned','anova','order','task','trained','random','head','tangent')",
 "('tabm','rfm','robust_kernel')":repr(tuple(d[0] for d in descriptions)),
 "[('tabm','M_single'),('rfm','F_fixed'),('robust_kernel','K_gaussian')]":"CONTROLS.items()",
 "frozen=read(ROOT/'OUTER_FREEZE.json');rows=[];control_ok=[]":
 "frozen=read(ROOT/'OUTER_FREEZE.json');rows=[];control_ok=[];tangent_ok=[]",
 "if choice['config']['id']=='K_gaussian' and choice['role']=='control':":
 "if choice['line']=='anova_kernel' and choice['role']=='control':",
 "    if len(control_ok)!=3 or not all(control_ok):":
 "        if choice['line']=='tangent_function' and choice['role']=='control':\n"
 "            archived=dict(np.load(SECOND/'results'/f'outer_G_gp_base_{fold}'/'prediction.npz',allow_pickle=False))\n"
 "            tangent_ok.append(np.array_equal(prediction['prediction'],archived['prediction']))\n"
 "    if len(tangent_ok)!=3 or not all(tangent_ok):\n"
 "        raise ValueError('Actual FIT GP starting function control failed exact reproduction')\n"
 "    if len(control_ok)!=3 or not all(control_ok):",
 "gaussian_historical_controls_byte_exact=True,reused_development_folds=True":
 "gaussian_historical_controls_byte_exact=True,actual_GP_starting_function_byte_exact=True,reused_development_folds=True",
}
for old,new in anchors.items():
    if old not in source:
        raise ValueError('Missing exact frozen-controller preparation anchor: '+old)
    source=source.replace(old,new)
# Preserve second actual initial comparator for each line (e.g. full attention,
# additive kernel or head-only tangent), not merely the weakest control.
source=source.replace("    write(ROOT/'OUTER_FREEZE.json',dict(selected=selected,",
    "            alternate=next(record for record in choices if record['config']['id'] in INITIAL and record['config']['id']!=control)\n"
    "            selected.append(dict(fold=fold,line=line,role='alternative_parent',source_job=alternate['id'],config=alternate['config'],steps=alternate['steps']))\n"
    "    write(ROOT/'OUTER_FREEZE.json',dict(selected=selected,")
(DEST/'controller.py').write_text(source,encoding='utf-8')
write(DEST/'GRAMMAR.json',grammar)
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text('''# Third independent structural phase

Actual prior phase: 24 inner measurements plus 12 unique blind outer refits, no failures; GrowNet stagewise/corrective selected stage0 throughout, measured crossfit gradient alternatives remained below stronger diagonal RFM, decoded loss below actual Gaussian. Gaussian and diagonal historical controls were bit-exact. All measured curves and hashes are in next_mechanisms_v2/FEEDBACK_REVIEW and REPRESENTATIVE_CURVES_REVIEW.

New hypotheses: field-decomposed main effects with a FIT-only sparse pair interaction graph; positive ANOVA covariance covering wider low-order interactions than the old three fixed pairs; finite-network PARAMETER-Jacobian function covariance around lawful FIT/random teachers. The old input-Jacobian retrieval mechanism is not this parameter covariance. Teacher residual memory is still a risk; no mechanism is assumed to guarantee generalization.

Keep actual two initial parent mechanisms per line, freeze own-inner graph/checkpoint before blind refit, enforce exact old Gaussian and actual fixed100 GP controls. Bounded structural grammar, one feedback branching generation, reused dev folds, related policy replay worlds, no calibrated noise floor. No official score reward, no original689 access, no external weights/data. Deployment requires actual full training and independent offline 322-row reproduction.
''',encoding='utf-8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
publisher=(ROOT/'next_mechanisms_v2/publish.py').read_text(encoding='utf-8')
publisher=publisher.replace('Add feedback-driven functional growth and cross-fitted metric learning',
                            'Add field-graph, ANOVA covariance and tangent-function structural research')
(DEST/'publish.py').write_text(publisher,encoding='utf-8')
print(str(DEST));print('initial',initial);print('controls',controls)
