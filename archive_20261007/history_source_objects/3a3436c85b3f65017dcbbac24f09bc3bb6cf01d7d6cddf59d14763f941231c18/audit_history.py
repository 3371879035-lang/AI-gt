"""Read all P8 scalar/curve evidence and old frozen representation sources."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=Path(r'D:\AI+钢铁2\research\20261003_until11')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(root,stem):
    jp=root/'jobs'/(stem+'.json');rp=root/'results'/(stem+'.json');j=json.loads(jp.read_text('utf-8'));r=json.loads(rp.read_text('utf-8'))
    assert r['status']=='completed'
    for key in ('fold','seed','source_hash','dataset_sha256','protocol_sha256','parent_recipe_hash'):assert j[key]==r[key]
    frozen={};source=Path(j['source_directory'])
    for name,digest in j['source_files'].items():assert sha(source/name)==digest;frozen[name]=digest
    cp=Path(r['curves_path']);curve=json.loads(cp.read_text('utf-8'));assert 'selection' in curve and 'refit' in curve
    assert sha(r['model_path'])==r['model_sha256']
    return dict(job=stem,module=j['module'],result_sha256=sha(rp),curves_sha256=sha(cp),model_sha256=r['model_sha256'],frozen_sources=frozen,
        delta=r['score_delta_vs_same_local_parent'],selected_epochs=r['selected_settings']['epochs'],fit_mae_min=r['train_metrics']['mae'][1],
        outer_mae_min=r['metrics']['mae'][1],selection_mae_min=r['selection_metrics']['mae'][1],
        full_curve_rows={key:len(curve[key]) for key in ('selection','refit')},
        full_curve_first_last={key:[curve[key][0],curve[key][-1]] for key in ('selection','refit')})
def main():
    p8=[bind(ROOT,'DREAM_P8_'+arm+'_'+fold) for arm in ('OnePass','TiedDepth') for fold in ('dev0','dev1')]
    old=[bind(OLD,eid+'_'+fold) for eid in ('DEC_E1_FrozenCommonHidden','EXP_F2_CrossHidden') for fold in ('dev0','dev1')]
    manifest=ROOT/'data/warm_experts/dev0/manifest.json';warm=json.loads(manifest.read_text('utf-8'))
    scope={phase:dict(members=len(item['entries']),coefficient_mass=sum(v['coefficient'] for v in item['entries'])) for phase,item in warm.items()}
    assert all(v['members']==13 for v in scope.values())
    report=dict(status='P8_COMPLETE_AND_CLOSEST_HISTORY_SOURCE_AUDIT',p8=p8,old=old,warm_scope=scope,warm_manifest_sha256=sha(manifest),
        causal_read='Cold predictors learn substantial fit response and real contracted refinement. Fit3.54-4.29min versus outer6.19-6.76; later selection-fit2.15-3.18 with deteriorating inner. Mixed depth effect rejects fixedP8, not all neural models or noise irreducibility.',
        proposed_difference='Frozen teacher physical values and numerical-input derivatives supervise a separate component student; original function preserving cross-hidden decoder has no teacher/compression objective, and weak common decoder uses fit labels rather than input-Jacobian targets.',
        limitations=['13 exported members carry0.42767857 ofTime coefficient mass, not complete19W07. Remaining supplied-parent contribution stays outside.',
            'No raw predictions, truth arrays or stored models decoded; artifact bytes hashed only.',
            'This is bounded specific-source coverage, not global absence proof.'])
    (HERE/'HISTORY_AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n','utf-8');print(json.dumps(dict(p8_completed=len(p8),old_completed=len(old),scope=scope)))
if __name__=='__main__':main()
