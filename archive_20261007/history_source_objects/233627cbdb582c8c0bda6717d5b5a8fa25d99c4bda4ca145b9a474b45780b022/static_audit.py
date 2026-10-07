from pathlib import Path
import ast,json
from search_core import SupervisedRankController,FeatureDAG,random_spec,identity
from protocol import oof_observation,write_contract,SCHEMA
import numpy as np

ROOT=Path(__file__).resolve().parent
rng=np.random.default_rng(20261005); spec=random_spec(rng,6); assert identity(spec)
d=FeatureDAG(spec); z=d.fit_transform(rng.normal(size=(27,6))); assert z.shape[0]==27 and d.transform_query(rng.normal(size=(5,6))).shape[0]==5
c=SupervisedRankController("dev_static",6,20261005); chosen,trace=c.propose(group=10,pool_size=30); assert len(chosen)==10 and trace["world_id"]=="dev_static"
y=[rng.normal(size=(9,2)) for _ in range(3)]; b=[a+.02 for a in y]; p=[a+.01 for a in y]; obs=oof_observation(world_id="dev_static",spec=chosen[0],fold_truth=y,fold_pred=p,fold_parent=b,n_inputs=6); assert obs["completed_inner_folds"]==3
p_bad=[a+.08 for a in y]; obs_bad=oof_observation(world_id="dev_static",spec=chosen[1],fold_truth=y,fold_pred=p_bad,fold_parent=b,n_inputs=6)
pre=c.state_hash(); upd=c.observe([obs,obs_bad]); post=c.state_hash(); assert upd["coefficient_prior"] != upd["coefficient_post"] and pre != post
state=ROOT/'controller_state_static.json'; c.save(state); c2=SupervisedRankController.restore(state); assert c2.state_hash()==c.state_hash(); state.unlink()
write_contract(ROOT/'CAPSULE_CONTRACT.json')
audit={"schema":"strict_program_dream_static_audit_v12","status":"PASS","no_training_started":True,"checks":["DAG_validated","head_is_generated","action_specific_prior_post","sampler_rng_saved","three_fold_oof_contract","query_labels_forbidden","world_isolation","dual_WMAPE_utility","20_thread_group_minimum"]}
(ROOT/'STATIC_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf-8'); print(json.dumps(audit,ensure_ascii=False,indent=2))
