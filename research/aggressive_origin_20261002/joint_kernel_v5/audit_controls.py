"""Actual same-recipe control replay; no local/official score subtraction."""
import os,json,time
from pathlib import Path
import numpy as np
from common import ROOT,read,write,identity,alive,metric
import controller
def run():
    if not (ROOT/'REPORT.json').exists():raise RuntimeError('Main finite stage must finish first')
    if alive(read(ROOT/'DRIVER.json')['identity']):raise RuntimeError('Driver still active')
    cfg=next(c for c in controller.GRAMMAR if c['id']=='J_independent_control');jobs=[]
    old=ROOT.parent/'kernel_v4';comparisons=[]
    for fold in ('dev0','dev1','dev2'):
        now=ROOT/'results'/('inner_J_independent_control_'+fold);before=old/'results'/('inner_K2_IMQ_'+fold)
        a=np.load(now/'prediction.npz')['prediction'];b=np.load(before/'prediction.npz')['prediction']
        if not np.array_equal(a,b):raise ValueError('Same inner historical kernel control differs')
        r=read(now/'RESULT.json');j=controller.job(cfg,fold,'outer',4,r['steps']);jobs.append(j)
        comparisons.append(dict(fold=fold,inner_control_byte_equal=True,inner_source_job='inner_K2_IMQ_'+fold,inner_actual_job=r['id'],steps=r['steps']))
    write(ROOT/'CONTROLS_FREEZE.json',dict(jobs=jobs,inner_control_equality=comparisons))
    pending=[j for j in jobs if not (Path(j['out'])/'RESULT.json').exists()]
    write(ROOT/'CONTROL_DRIVER.json',dict(identity=identity(os.getpid())))
    if pending:controller.batch(pending,'historical_control_replay')
    for row,j in zip(comparisons,jobs):
        now=Path(j['out']);before=old/'results'/('outer_K2_IMQ_'+j['fold'])
        if not before.exists():raise ValueError('The historical outer source is not this actual kernel graph')
        a=np.load(now/'prediction.npz')['prediction'];b=np.load(before/'prediction.npz')['prediction']
        if not np.array_equal(a,b):raise ValueError('Same outer historical kernel control differs')
        row['outer_control_byte_equal']=True;row['outer_source_job']='outer_K2_IMQ_'+j['fold']
    results=read(ROOT/'OUTER_REVIEW.json')['families'][0]['folds'];gains=[]
    for r in results:
        labels=np.load(ROOT/'metrics_only'/(r['fold']+'.npz'));oldp=np.load(old/'results'/('outer_K2_IMQ_'+r['fold'])/'prediction.npz')['prediction'];before=metric(labels['y'],oldp)
        gains.append(dict(fold=r['fold'],selected_job=r['id'],actual_kernel_parent=before,child=r['metrics'],delta=r['metrics']['score']-before['score']))
    write(ROOT/'ACTUAL_KERNEL_PARENT_REVIEW.json',dict(controls=comparisons,parent_child=gains,mean_local_delta=float(np.mean([g['delta'] for g in gains])),official_score_used=False,pristine_confirmation=False))
    print(json.dumps(read(ROOT/'ACTUAL_KERNEL_PARENT_REVIEW.json'),ensure_ascii=False))
if __name__=='__main__':run()
