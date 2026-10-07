"""Freeze a narrow V32 continuous-training line; no long job is launched here."""
import argparse,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
from common import read,write,sha
from deep_model import RUNG_POINTS
from column_runtime import recommended_configs

ROOT=Path(__file__).resolve().parent
OLD=Path('D:/AI+钢铁/research/bold_search_20261002/column_origin_v32')
SOURCES=['common.py','column_runtime.py','deep_model.py','worker.py']

def main():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Already frozen')
    if not read(ROOT/'TESTS.json')['passed'] or not read(ROOT/'ACTUAL_PREFIX_GATE.json')['passed']:raise ValueError('Engineering/actual gates')
    prior=read(OLD/'SESSION.json');plans=prior['plans']
    for fold,plan in plans.items():
        for stage in ('inner','outer'):
            if sha(plan[stage])!=plan[stage+'_sha256']:raise ValueError('Data changed')
            d=dict(np.load(plan[stage],allow_pickle=False))
            expected={'fit_x','fit_y','fit_ids','query_x','query_ids'}
            if stage=='inner':expected|={'selection_y','parent_prediction'}
            if set(d)!=expected or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Data-role isolation')
    grammar=[]
    for c in recommended_configs():
        if c['mechanism'] not in ('row_only','induced_column','query_scaling_pc'):continue
        c=dict(c);c.update(id='D_'+c['origin']+'_'+c['mechanism'],method='deep_column_continuation',
            max_steps=32768,checkpoints=RUNG_POINTS,line='deep_transformer',
            fixed_learning_rate=True,initial_support_grace_steps=8192)
        grammar.append(c)
    snap=ROOT/'snapshot';snap.mkdir()
    for name in SOURCES:shutil.copy2(ROOT/name,snap/name)
    hashes={name:sha(snap/name) for name in SOURCES}
    session=dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(),sources=hashes,
        snapshot=str(snap),plans=plans,seed=20261002,grammar=grammar,rungs=RUNG_POINTS,
        minimum_cold_observation_steps=8192,max_steps=32768,late_no_new_inner_high_patience=4,
        historical_source_sha256=prior['sources']['column_model.py'],lineage=prior['lineage'],
        development_folds_reused=True,original_confirmation_used=False,outer_reward_used=False,
        official_scores_in_gradient_epoch_policy=False,cpu_only=True,new_architecture_claim=False,
        final_export_interface='Model.advance(fixed=True,target_steps=frozen_step) then select_for_inference/pickle/predict',
        data_may_contain_private_FIT_memory=True)
    write(ROOT/'SESSION.json',session);write(ROOT/'GRAMMAR.json',grammar)
    jobs=[]
    for c in grammar:
        for fold,plan in plans.items():
            jid='inner_'+c['id']+'_'+fold+'_320'
            job=dict(id=jid,job_id=jid,fold=fold,stage='inner',config=c,target_steps=320,
                parent_checkpoint=None,resource_threads=1,seed=session['seed'],sources=hashes,
                snapshot=str(snap),data=plan['inner'],data_sha256=plan['inner_sha256'],out=str(ROOT/'results'/jid))
            write(ROOT/'jobs'/(jid+'.json'),job);jobs.append(job)
    write(ROOT/'PREPARED_JOBS.json',dict(jobs=jobs,long_training_started=False))
    print('prepared '+str(len(jobs))+' initial jobs; no worker started')

if __name__=='__main__':main()
