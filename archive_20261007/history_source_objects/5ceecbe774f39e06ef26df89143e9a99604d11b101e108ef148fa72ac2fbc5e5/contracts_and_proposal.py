from pathlib import Path
import hashlib,json
import numpy as np
import torch
from local_vicinal import Prep,partners,augment,fit_predict,DEFAULTS,Model
here=Path(__file__).parent;root=here.parents[1]
torch.set_num_threads(1)
rng=np.random.default_rng(17);x=rng.normal(size=(20,22));x[:,-1]=np.arange(20)%2
names=['f'+str(i) for i in range(21)]+['spout_no'];y=np.ones((20,2))*30;y[:,1]+=x[:,0];parent=np.ones((20,2))*29
p=Prep(x,names);pair=partners(x,p);vx,vy,vp=augment(x,y,parent,pair,True,np.zeros(20,bool))
checks={'same_spout_only':bool(np.array_equal(vx[:,-1],x[:,-1])),
 'nonself_when_support_exists':bool(np.all(pair!=np.arange(20))),
 'auxiliary_residual_is_endpoint_average':bool(np.allclose(vy-vp,.5*((y-parent)+(y-parent)[pair]))),
 'pair_target_independent':bool(np.array_equal(pair,partners(x,p))),
 'deterministic_ties':bool(np.array_equal(partners(x,p),partners(x,p)))}
for arm in ('midpoint','endpoint'):
 z=fit_predict({'arm':arm},x,y,parent,x[:3],parent[:3],names,2026100301,selected_settings={**DEFAULTS,'arm':arm,'epochs':2})
 checkpoint=here/('synthetic_'+arm+'.pt');z['model'].save(checkpoint)
 checks[arm+'_cold_exact']=bool(np.array_equal(Model.load(checkpoint).predict(x[:3],parent[:3]),z['prediction']))
 checks[arm+'_Iron_exact_parent']=bool(np.array_equal(z['prediction'][:,0],parent[:3,0]))
 checks[arm+'_explicit_loss_split']=z['curves'][-1]['endpoint_empirical_physical_L1'] is not None and z['curves'][-1]['auxiliary_residual_consistency'] is not None
 z0=fit_predict({'arm':arm},x,y,parent,x[:3],parent[:3],names,2026100301,selected_settings={**DEFAULTS,'arm':arm,'epochs':0})
 checks[arm+'_zero_exact']=bool(np.array_equal(z0['prediction'],parent[:3]))
assert all(checks.values()),checks
(here/'SYNTHETIC_CONTRACT_RESULTS.json').write_text(json.dumps({'status':'PASS','checks':checks,'real_training_started':False},indent=2),encoding='utf-8')
sources=[root/'reviews/POWER_ALGEBRA_ROOT_RESULT_REVIEW.json',root/'artifacts/DREAM_P3_Product_dev0/curves.json',root/'artifacts/DREAM_P3_Product_dev1/curves.json',
Path('D:/AI+钢铁/research/overnight_breakthrough_20261003/POSTMORTEM_BUDGET_AND_GENERALIZATION_20261003.txt'),
Path('D:/AI+钢铁/research/overnight_breakthrough_20261003/rank_geometry_recovery_v1/snapshot/model.py'),
Path('D:/AI+钢铁/research/overnight_breakthrough_20261003/rank_geometry_recovery_v1/ROOT_TERMINAL_REVIEW_0705.json'),
Path('D:/AI+钢铁2/research/20261002_until22/snapshots/2d67d2a2a90ceffc97f3/retrieval_models.py'),
Path('D:/AI+钢铁2/research/20261002_until22/snapshots/14c51113c340155454b4/pair_context.py')]
bind=lambda f:dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest())
proposal=dict(id='MODEL_DREAM_P4_LOCAL_RESIDUAL_VICINAL_CONSISTENCY',author='independent live gpt-6.1-sol',status='SOURCE_SYNTHETIC_READY_AWAIT_ROOT_GATE',real_training_started=False,
 absorbed_feedback='Complete P3 root-reviewed negative: product-control negligible, both dev1 choosezero, dev0 early inner gain did not transfer; no noise floor inference. D1 pending is not failure.',
 retired_draft='ordinal_geometry.py only Prep dependency used. Target-ranked standalone geometry + literal support-value decoder already trained deeply in supplied original-tree RNC source/results. Triplet/median draft is NOT eligible and receives no real fit. Only its fit-local Prep is reused in current code.',
 hypothesis='Current empirical fit reduction with poor transfer may admit an overly unconstrained residual function between neighboring observations. Test a local residual midpoint consistency constraint, not a changed neighbor representation or decoder.',
 mechanism='For each fit row choose nearest nonself fit-X numeric neighbor sharing nominal spout. No target or query enters neighbor selection. Residual network delta(X) serves W07(X)+delta(X). Primary endpoint physical L1 risk is separate from auxiliary abs(delta(Xmid)-(r_i+r_j)/2) in native minutes, with r=y-W07 at legal observed endpoints only. Auxiliary is a declared inductive regularizer, never a true midpoint label or physical serving loss there. No midpoint teacher evaluation or interpolated parent claim.',
 control='Identical residual graph, exact initialization, optimizer, minibatch indices, two passes/sample and compute budget. Endpoint arm replaces each virtual midpoint by a seeded random endpoint and its observed residual, retaining primary endpoint empirical risk. Both .5 primary+.5 auxiliary; no penalty/lr/rank/width sweep.',
 coverage='Read actual ModernNCA pooled L1 metric, pair-context pair/pooled losses, RNC target-rank geometry/literal kernel and completed deep terminal records. None contains this fit-feature-local midpoint residual consistency term. Bounded targeted source search mixup/mix_up/CutMix/vicinal/interpolated-label under until11/until22 and supplied overnight tree yielded no implementation. Not exhaustive historical novelty proof; local interpolation is an inductive assumption, not new true data.',
 protocol=dict(folds=['dev0','dev1'],arms=['endpoint','midpoint'],seed=2026100301,recipe=DEFAULTS,
 inner='worker_template.learning_calls internal B selects Time MAE min including epoch0 exactW07. Selection/refit prep and partner graph fit their own respective fit rows. Refit exact selected epoch and same fixed recipe. No outer labels in fit/teacher/epoch/calibration.',
 parent='Root binds exact data/parents_w07 fold hashes/metadata/recipe when freezing; Iron exactly matched W07 tonnes. Time minutes; elapsed seconds.',
 family='Four jobs complete and root-review before policy outcome; fixed negative retires both recipe arms, no nuisance sweeps.',
 boundaries='Native spout never interpolated. Virtualpoints only declared derived fit augmentation; no timestamps, sample order, extra truth, external weights/data/paidAPI. Only official train. All dev reused; local evidence not official gain.'),
 read_bindings=[bind(f) for f in sources],source_bindings=[bind(here/f) for f in ['local_vicinal.py','ordinal_geometry.py','contracts_and_proposal.py']],
 policy_decision='Source-authored feedback-driven reselect: retire P3 and covered target-near ordinal draft; submit only fixed local residual vicinal family to current reviewed fresh-independent policy, while D1 pending.',unknown_scores=True)
(here/'CAUSAL_PROPOSAL.json').write_text(json.dumps(proposal,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'synthetic_checks':len(checks),'status':proposal['status']}))
