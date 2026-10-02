from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import torch

def run_r09(pack,x,y,groups,session,dest,fold,start,metric,compose,sha,fit,evaluate):
    from model import fit_transfer,evaluate_transfer,save_transfer,load_transfer
    tr,va,it,st=[pack[k] for k in ('train','valid','inner_train','inner_stop')]
    parent=pack['w07_valid']; cfg0=session['arms']['pc0']
    base_preds=[];cand_preds=[];records=[]
    for seed in session['candidate_seeds']:
        _,inner_pc=fit(x[it],y[it,1],pack['w07_inner_train'][:,1],pack['w07_components_inner_train'],groups,cfg0,seed,
            stop=(x[st],y[st,1],pack['w07_inner_stop'][:,1],pack['w07_components_inner_stop']))
        pc,state_pc=fit(x[tr],y[tr,1],pack['w07_train'][:,1],pack['w07_components_train'],groups,cfg0,seed,epochs=inner_pc['selected_epochs'])
        pcraw,_=evaluate(pc,state_pc,x[va],parent[:,1],pack['w07_components_valid'])
        pcbase=pcraw if inner_pc['selected_epochs']>0 else parent[:,1].copy()
        _,inner_t=fit_transfer(x[it],y[it,1],pack['w07_components_inner_train'][:,0],seed,
            stop=(x[st],y[st,1],pack['w07_components_inner_stop'][:,0]))
        tm,ts=fit_transfer(x[tr],y[tr,1],pack['w07_components_train'][:,0],seed,epochs=inner_t['selected_epochs'])
        raw,diag=evaluate_transfer(tm,ts,x[va],pack['w07_components_valid'][:,0],pcbase)
        active=inner_t['selected_epochs']>0
        cand=raw if active else pcbase.copy()
        pcfile=Path(dest)/f'pc0_{seed}.pt'; torch.save({'weights':pc.state_dict(),'state':state_pc},pcfile)
        tf=Path(dest)/f'transfer_{seed}.pt'; save_transfer(tf,tm,ts);tm2,ts2=load_transfer(tf)
        q,_=evaluate_transfer(tm2,ts2,x[va],pack['w07_components_valid'][:,0],pcbase)
        if not np.array_equal(q,raw): raise AssertionError('Transfer checkpoint roundtrip mismatch')
        pm=metric(y[va],compose(parent,pcbase)); cm=metric(y[va],compose(parent,cand))
        records.append({'seed':seed,'selected_epochs':inner_t['selected_epochs'],'transfer_inner_curve':inner_t['curve'],
            'pc0_selected_epochs':inner_pc['selected_epochs'],'matched_parent_metrics':pm,'metrics':cm,'delta':cm['score']-pm['score'],
            'active_transfer':active,'correction_mae':float(np.abs(diag['additive_correction']).mean()),
            'correction_max_abs':float(np.abs(diag['additive_correction']).max()),'checkpoint_sha256':sha(tf),'roundtrip_exact':True})
        base_preds.append(pcbase);cand_preds.append(cand)
        print('FIT_COMPLETE r09',fold,seed,records[-1]['delta'],'active',active,flush=True)
    base=np.mean(base_preds,axis=0);cand=np.mean(cand_preds,axis=0)
    pm=metric(y[va],compose(parent,base));cm=metric(y[va],compose(parent,cand))
    np.savez_compressed(Path(dest)/'ensemble.npz',valid=va,w07_parent=parent,matched_pc0_time=base,pred=compose(parent,cand),y=y[va])
    return {'status':'completed','arm':'r09','fold':fold,'parent_metrics':pm,'metrics':cm,'delta':cm['score']-pm['score'],
        'w07_parent_metrics':metric(y[va],parent),'workers':records,'seconds':time.monotonic()-start,
        'parent_kind':'matched same-seed confirmed pc0 mixer; transfer learned on paired W07b B component',
        'official_score_used_for_fit':False,'test_data_read':False,'submission_created':False,
        'scope':'R09-style fixed additive correction transfer; paired objective uses B component, not pc0 residual.'}
