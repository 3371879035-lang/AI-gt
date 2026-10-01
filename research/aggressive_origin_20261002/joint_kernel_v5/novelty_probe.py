"""Protected structural novelty budget: test the actually unmeasured triple arm."""
import os
from pathlib import Path
from common import ROOT,read,write,alive,identity,metric
import controller
import numpy as np
def run():
    if alive(read(ROOT/'DRIVER.json')['identity']):raise RuntimeError('Main driver active')
    cfg=next(c for c in controller.GRAMMAR if c['id']=='J3_learned')
    if any((ROOT/'results'/('inner_J3_learned_'+f)/'RESULT.json').exists() for f in ['dev0','dev1','dev2']):raise RuntimeError('Novel branch already measured')
    write(ROOT/'NOVELTY_DRIVER.json',dict(identity=identity(os.getpid())))
    jobs=[controller.job(cfg,f,'inner',5) for f in ('dev0','dev1','dev2')]
    write(ROOT/'NOVELTY_PROPOSAL.json',dict(reason='Bayesian policy left this genuinely different triple latent kernel unvisited; reserve novelty budget rather than infer its outcome from pair arms',jobs=jobs,official_reward_used=False))
    controller.batch(jobs,'protected_triple_novelty');rows=[];outer=[]
    for j in jobs:
        child=read(Path(j['out'])/'RESULT.json');parent=read(ROOT/'results'/('inner_J_learned_'+j['fold'])/'RESULT.json');gain=child['metrics']['score']-parent['metrics']['score']
        row=dict(fold=j['fold'],actual_parent=parent['id'],child=child['id'],inner_delta_vs_actual_joint_parent=gain,steps=child['steps'])
        if gain>0:outer.append(controller.job(cfg,j['fold'],'outer',6,child['steps']));row['own_fold_outer_selected']=True
        else:row['own_fold_outer_selected']=False
        rows.append(row)
    write(ROOT/'NOVELTY_FREEZE.json',dict(inner=rows,outer_jobs=outer))
    if outer:
        controller.batch(outer,'protected_triple_outer')
        for j in outer:
            p=np.load(Path(j['out'])/'prediction.npz')['prediction'];d=np.load(ROOT/'metrics_only'/(j['fold']+'.npz'));current=metric(d['y'],p);base=next(r for r in read(ROOT/'OUTER_REVIEW.json')['families'][0]['folds'] if r['fold']==j['fold'])
            next(r for r in rows if r['fold']==j['fold']).update(outer_metrics=current,outer_delta_vs_actual_joint_parent=current['score']-base['metrics']['score'])
    write(ROOT/'NOVELTY_REVIEW.json',dict(status='completed',rows=rows,pristine_confirmation=False,official_feedback_used=False))
    print(__import__('json').dumps(read(ROOT/'NOVELTY_REVIEW.json'),ensure_ascii=False))
if __name__=='__main__':run()
