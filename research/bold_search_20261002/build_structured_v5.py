"""Freeze protected, independent conditional-distribution and loss mechanisms."""
import shutil, importlib.util,sys
from pathlib import Path
from common import ROOT, read, write, sha

DEST=ROOT/'structured_residual_v5'
OLD=ROOT/'t2_offset_v4'
if DEST.exists():
    allowed={'common.py','worker.py','launch.py','publish.py','residual_model.py',
             'honest_model.py','test_honest_model.py','honest_model_METHOD.md',
             'loss_model.py','test_loss_model.py','loss_model_METHOD.md',
             'conditioned_model.py','router.py'}
    if sys.argv[1:]!=['--resume-import-repair'] or {p.name for p in DEST.iterdir()}!=allowed:
        raise FileExistsError('Only the exact unstarted task-owned import-repair partial stage may resume')
for line in ('honest_residual_v5','residual_loss_v5'):
    gate=read(ROOT/line/'READY.json')
    if not gate['passed'] or sha(ROOT/line/'model.py')!=gate['source_sha256']:
        raise ValueError('New model gate/hash mismatch: '+line)
if not read(ROOT/'T2_BASE_AUDIT.json')['valid']:
    raise ValueError('Actual T2 provenance audit required')
DEST.mkdir(exist_ok=True)
for name in ('common.py','worker.py','launch.py','publish.py'):
    shutil.copy2(OLD/name,DEST/name)
shutil.copy2(OLD/'residual_model.py',DEST/'residual_model.py')
for origin,target in [('honest_residual_v5','honest_model'),('residual_loss_v5','loss_model')]:
    shutil.copy2(ROOT/origin/'model.py',DEST/(target+'.py'))
    test=(ROOT/origin/'test_model.py').read_text(encoding='utf-8')
    test=test.replace('from model import','from '+target+' import').replace('import model\n','import '+target+' as model\n')
    (DEST/('test_'+target+'.py')).write_text(test,encoding='utf-8')
    shutil.copy2(ROOT/origin/'METHOD.md',DEST/(target+'_METHOD.md'))
(DEST/'conditioned_model.py').write_text('''"""Change finite IMQ function coordinates, not the actual T2 data source."""
import math
import numpy as np
import torch
from residual_model import T2ResidualPrior,validate_input
class ConditionedIMQ(T2ResidualPrior):
    def _conditioning(self,x):
        x=validate_input(x)
        kind=self.cfg.get('conditioning','mean')
        raw=np.asarray(x[:,:22],float)
        if kind=='raw':return raw
        if kind=='mean':return np.column_stack((raw,np.log(x[:,-2:]/self.units)))
        if kind=='factor':
            logtime=np.log(x[:,-1]/self.units[1])
            lograte=np.log((x[:,-2]/x[:,-1])/(self.units[0]/self.units[1]))
            return np.column_stack((raw,lograte,logtime))
        raise ValueError('Unknown conditioning coordinates')
    def _raw_features(self,z):
        distances=z.unsqueeze(-1)-self.knots.unsqueeze(0)
        basis=(1.+.6*distances.square()).rsqrt()/math.sqrt(6.)
        columns=[basis.flatten(1),torch.ones((len(z),1),dtype=z.dtype)*.4]
        # Only the declared finite historical pair prior; no label-selected query pairs.
        for a,b in self.pairs:
            if max(a,b)<z.shape[1]:columns.append(basis[:,a]*basis[:,b])
        value=torch.cat(columns,1)
        output=torch.zeros((len(z),2,2*value.shape[1]),dtype=z.dtype)
        output[:,0,:value.shape[1]]=value;output[:,1,value.shape[1]:]=value
        return output
def create(cfg):return ConditionedIMQ(cfg)
''',encoding='utf-8')
(DEST/'router.py').write_text('''def create(config):
    line=config['line']
    if line=='t2_conditional':
        from conditioned_model import create as factory
    elif line=='t2_l1':
        from loss_model import create as factory
    elif line=='t2_honest':
        from honest_model import create as factory
    else:raise ValueError('Unknown structural line')
    return factory(config)
''',encoding='utf-8')
grammar=[dict(id='I_actual_T2',method='t2_control',line='t2_conditional',max_steps=60),
         *[dict(id='I_'+coordinate,method='imq_function',line='t2_conditional',
                max_steps=60,conditioning=coordinate) for coordinate in ('raw','mean','factor')]]
for line,module_name,names in [('t2_l1','loss_model',['L_actual_T2','L_independent','L_coupled']),
                              ('t2_honest','honest_model',['H_actual_T2','H_time','H_dual'])]:
    spec=importlib.util.spec_from_file_location(module_name,DEST/(module_name+'.py'))
    module=importlib.util.module_from_spec(spec);sys.modules[module_name]=module;spec.loader.exec_module(module)
    configs=module.recommended_configs()
    if len(configs)!=3:raise ValueError('Each new line needs exact control and two declared mechanisms')
    for name,config in zip(names,configs):
        config=dict(config,id=name,line=line);grammar.append(config)
write(DEST/'GRAMMAR.json',grammar)
source=(OLD/'controller.py').read_text(encoding='utf-8')
initial=['I_actual_T2','I_raw','L_actual_T2','L_independent','H_actual_T2','H_time']
replacements={
 "SOURCES=['common.py','router.py','worker.py','residual_model.py']":
 "SOURCES=['common.py','router.py','worker.py','residual_model.py','conditioned_model.py','loss_model.py','honest_model.py']",
 "INITIAL=['TR_actual_T2', 'TR_random_head']":"INITIAL="+repr(initial),
 "keys=('t2_function',)":"keys=('t2_conditional','t2_l1','t2_honest')",
 "mechanisms=('random','head','full','imq','function')":"mechanisms=('raw','mean','factor','coupled','independent','time','dual','median')",
 "('t2_function',)":"('t2_conditional','t2_l1','t2_honest')",
 "[('t2_function','TR_actual_T2')]":"[('t2_conditional','I_actual_T2'),('t2_l1','L_actual_T2'),('t2_honest','H_actual_T2')]",
 "if len(control_ok)!=3 or not all(control_ok):":"if len(control_ok)!=9 or not all(control_ok):",
 "        if ranked:\n            proposed.append(ranked[0]['config'])":
 "        if ranked:\n            # All conditioning origins have protected exposure before any efficacy claim.\n            count=len(ranked) if line=='t2_conditional' else 1\n            proposed.extend(item['config'] for item in ranked[:count])",
}
for old,new in replacements.items():
    if old not in source:raise ValueError('Missing exact controller anchor: '+old)
    source=source.replace(old,new)
(DEST/'controller.py').write_text(source,encoding='utf-8')
checks=(OLD/'run_checks.py').read_text(encoding='utf-8')
checks=checks.replace("('test_residual',)","('test_loss_model','test_honest_model','test_conditioned')")
(DEST/'run_checks.py').write_text(checks,encoding='utf-8')
(DEST/'test_conditioned.py').write_text('''import unittest,pickle
import numpy as np
from conditioned_model import create
class ConditionedChecks(unittest.TestCase):
    def sample(self):
        rng=np.random.default_rng(420)
        raw=rng.normal(size=(25,22));base=np.column_stack((300.+5.*raw[:,0],100.+raw[:,1]))
        return np.column_stack((raw,base)),base*np.exp(.01*rng.normal(size=(25,2)))
    def test_coordinates_control_and_fixed(self):
        x,y=self.sample()
        for kind in ('raw','mean','factor'):
            cfg=dict(method='imq_function',conditioning=kind,max_steps=10)
            a=create(cfg);h=a.fit(x[:18],y[:18],selection=(x[18:],y[18:]),fixed=10,seed=1)
            b=create(cfg);b.fit(x[:18],y[:18],selection='malformed unused',fixed=10,seed=1)
            self.assertTrue(np.array_equal(a.predict(x[18:]),b.predict(x[18:])))
            self.assertTrue(np.array_equal(a.predict(x),pickle.loads(pickle.dumps(a)).predict(x)))
            self.assertEqual(a._conditioning(x).shape[1],22 if kind=='raw' else 24)
    def test_baseline_and_fit_coordinates(self):
        x,y=self.sample()
        m=create(dict(method='t2_control'));m.fit(x[:18],y[:18],fixed=0)
        self.assertTrue(np.array_equal(m.predict(x),x[:,-2:]))
        for kind in ('raw','mean','factor'):
            m=create(dict(method='imq_function',conditioning=kind));m.fit(x[:18],y[:18],fixed=0)
            before=m.center.copy();m.predict(x[18:]*np.tile(np.r_[np.ones(22)*100,1,1],(7,1)))
            self.assertTrue(np.array_equal(before,m.center))
''',encoding='utf-8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'))
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text('''# Protected changes of conditional distribution, function coordinates and official loss

Actual T2 V4 was fully measured: random functional priors shrink and matched outer mean is only +0.0001713314, mixed folds. IMQ was NOT measured and cannot be called failed. This phase measures all three IMQ coordinate origins (raw fields, two legitimate predicted means, predicted rate/Time). Coordinates do not add information: they change the finite low-order covariance prior. The other independently authored lines change original-unit dual absolute-loss function learning and honest conditional-median forest supervision. Coupled correction must have genuinely different field supports, not just an invertible reparameterization of identical unrestricted heads.

Honest per-tree partition and leaf-estimation FIT samples are disjoint. Tree partition truth and leaf empirical residuals are official FIT only. OOF parent origin is bound to the independently audited DATA_MANIFEST, not assumed from numerical columns. Every exact-T2 control is rechecked under its new source. All conditional origins have protected measured exposure; own-fold Bayesian feedback determines subsequent branch order in a finite grammar. This is a bounded implementation, not full-paper self-research or calibrated strategy superiority.

All inner graphs/epochs are frozen before blind refits; original689 never enters policy. Development folds have been reused extensively and are disclosed. A positive result still needs full2754 training, audited322 parent inference, source-complete offline rerun and real ZIP validation. No official score rewards or automated contest submission.
''',encoding='utf-8')
(DEST/'SUPERVISOR.txt').write_text((ROOT/'SUPERVISOR.txt').read_text(encoding='utf-8'),encoding='utf-8')
print(str(DEST))
