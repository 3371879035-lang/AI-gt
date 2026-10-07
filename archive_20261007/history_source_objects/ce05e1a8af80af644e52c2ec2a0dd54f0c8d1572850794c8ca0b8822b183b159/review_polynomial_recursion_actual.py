"""Causal review of active, but inadequate, polynomial-layer expansion."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
ROOT=Path(__file__).resolve().parent
D=ROOT/'line_mechanism/constructive_polynomial/recursion_boundary'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    a=json.loads((D/'ACTUAL_COMPACT.json').read_text('utf-8'))
    assert a['status']=='PASS_ACTUAL_WORKER_NOT_FORMAL_FROZEN'
    assert not a['outer_y_decoded'] and not a['outer_metrics_computed']
    assert a['module_sha256']==sha(D/'gmdh_model.py') and a['helper_sha256']==sha(D/'actual_engineering.py')
    summaries={}
    for arm,item in a['arms'].items():
        assert sha(D/(arm+'_ACTUAL_MODEL.json'))==item['model_sha256']
        assert sha(D/(arm+'_ACTUAL_CURVES.json'))==item['curve_sha256']
        json.loads((D/(arm+'_ACTUAL_CURVES.json')).read_text('utf-8'))
        assert item['same_process_cold_bitwise'] and item['fresh_process_cold_bitwise']
        summaries[arm]=item
    model=json.loads((D/'composed_ACTUAL_MODEL.json').read_text('utf-8'))
    f={f'x{i}':model['names'][v['index']] for i,v in enumerate(model['features'])}
    first=model['diagnostics']['layers'][0]
    retained={n['id']:n for n in first['candidate_bindings'] if n['id'] in first['retained']}
    used=sorted({f[p] for n in retained.values() for p in n['parents']})
    later=[q for q in model['nodes'] if q['id'].startswith(('L2','L3','L4'))]
    assert all(p not in f for n in later for p in n['parents'])
    diagnosis=('Corrected topology progress genuinely generates4 polynomial layers. Refit regularity '
        'MAE13.39593->12.72417->12.45537->12.36117 decreases, yet remains worse than all-field affine11.35183. '
        'Both arms still serve affine and retain identical inner11.79056s. The selected first-layer8 '
        'units use only8/22 raw fields. Later layers cannot introduce any previously discarded raw field; '
        'coal_rate/coke_rate/air_press_ratio/upper_press_diff from the known Time recipe are excluded. '
        'This is an exact graph-access bottleneck, not causal proof those fields improve prediction. '
        'A raw-retention child can preserve original field IDs alongside previous units without changing '
        '8/4/ridge/split/solver/progress or served baseline. Generic rawskip is already in older MLP/cascade '
        'graphs; novelty is only this learner grammar intervention. Candidate opportunities/capacity co-vary. '
        'Do not repeat this previous-only recipe or claim irreducible noise/GPU limitation.')
    out=dict(status='ROOT_READ_REAL_FOUR_LAYER_UNDERFIT_RAW_ACCESS_CHILD_SOURCE_ONLY',
        time=datetime.now(timezone.utc).isoformat(),actual_sha256=sha(D/'ACTUAL_COMPACT.json'),
        source_sha256=a['module_sha256'],actual=a,first_layer_retained_raw_fields=used,
        total_raw_fields=len(model['names']),later_raw_access=False,diagnosis=diagnosis,
        formal_jobs_added=0,new_candidate=False,outer_scored=False,
        source_child='line_mechanism/constructive_polynomial/raw_retention')
    (ROOT/'reviews/POLYNOMIAL_RECURSION_ACTUAL_ROOT_REVIEW.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n','utf-8')
    p=ROOT/'RESEARCH_PLAN.json';plan=json.loads(p.read_text('utf-8'))
    plan['latest_causal_followup']=dict(status='ACTIVE_POLYNOMIAL_RECURSION_UNDERFIT_RAW_ACCESS_SOURCE_CHILD',
      next_directory=out['source_child'],stage='source_and_synthetic_only',new_candidate=False,
      actual_parent_review='reviews/POLYNOMIAL_RECURSION_ACTUAL_ROOT_REVIEW.json')
    plan['polynomial_recursion_feedback']=diagnosis
    p.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n','utf-8')
    sp=ROOT/'SUPERVISOR.txt'
    sp.write_text(out['time']+' 最新recursive child actual：root读main diff/tests与两arm原worker真实selection→refit/coldload，.848s，composed确实4层regularity13.40→12.36但不如全field affine11.35、最终仍affine，inner11.79。第一层保留unit实际只含8/22 rawfield，此后无法引入丢弃的coal/coke/air_press_ratio/upper_press_diff。raw_retention新child仅source/tests，保留rawID+前层unit，无8/4/ridge等扫参数； genericrawskip旧MLP/cascade已做不冒称全局新，候选机会容量共变。v1/v2字节不改、outery工程NaN未评分、无新正式job仍102。source/tests root亲读再一次actualgate，11:00后不新开。\n'+sp.read_text('utf-8'),'utf-8')
    print(json.dumps(dict(status=out['status'],retained_raw_fields=len(used),new_candidate=False)))
if __name__=='__main__':main()
