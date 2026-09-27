"""Freeze model-authored first mechanisms and the exact selection request.

This is batch construction, not an automatic mutation menu. Future batches
require review of measured feedback and a new proposal artifact.
"""
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'structural_dream_20260927_r12_roots'
REPO=HERE.parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('root_research',ROOT/'research.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)


def main():
    p=r.prepare();created=r.now()
    context=dict(baseline=p['baseline'],split='dev0',seed=260927,
                 metric='joint_wmape_score_v1',evidence_group=p['evidence_group'])
    candidates=[];proposals=[]
    arms=[('memory_attention','memory',dict(attention=True,main_recipe=p['baseline_recipe']['neural_recipe']),
           'memory_distance',dict(attention=False,main_recipe=p['baseline_recipe']['neural_recipe']),
           'Query-conditioned neighbor weights exploit residual structure beyond fixed distances'),
          ('masked_pretrain_time','masked',dict(pretrain=True,target_scope='time'),
           'masked_random_time',dict(pretrain=False,target_scope='time'),
           'Masked covariate reconstruction helps an independent Time encoder generalize'),
          ('masked_pretrain_iron','masked',dict(pretrain=True,target_scope='iron'),
           'masked_random_iron',dict(pretrain=False,target_scope='iron'),
           'Iron may benefit from unsupervised covariate structure differently from Time')]
    for ident,module,recipe,control,control_recipe,hypothesis in arms:
        for job_id,q in ((control,control_recipe),(ident,recipe)):
            candidates.append(dict(id=job_id,module=module,recipe=q,seed=260927,kind='candidate',
                hypothesis=hypothesis,mechanism_control=control,parent_id=None))
        proposals.append(dict(id=ident,family=module,component=ident,parent_id=None,based_on=[],
            created_at=created,split_role='development',uses_confirmation=False,hypothesis=hypothesis,
            falsifier='No paired mechanism gain; investigate curves and train-size mismatch before at most two justified children',
            operations=['replace representation mechanism'],new_component=True,consecutive_mechanism_failures=0,
            context=context,batch_path=(ROOT/'runs/dev0/BATCH.json').relative_to(REPO).as_posix(),candidate_job_ids=[ident]))
    r.write(ROOT/'CANDIDATES.json',candidates)
    r.freeze(candidates)
    request=dict(schema_version=1,round_id='r12_dev0',cutoff=r.now(),proposal_budget=3,context=context,
        policy=dict(id='policy0',gain_weight=1.,novelty_weight=.002,gap_weight=0.,cost_weight=0.,
                    stall_patience=3,edit_budget=2,protected_novel_slots=1),history=[],proposals=proposals,
        resource_policy=dict(reserve_gib=2.5,reserve_threads=2,target_cpu_percent=85,
                             ramp_interval=4.,warmup_seconds=8.,timeout_seconds=2700))
    r.write(HERE/'R12_REQUEST.json',request)
    print(json.dumps(dict(frozen_jobs=len(candidates)+2,proposals=len(proposals),request=str(HERE/'R12_REQUEST.json'))))


if __name__=='__main__':main()
