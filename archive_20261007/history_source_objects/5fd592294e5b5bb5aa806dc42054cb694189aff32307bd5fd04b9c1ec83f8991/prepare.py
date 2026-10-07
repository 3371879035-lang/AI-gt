"""Isolated T2 restoration: copy source and recorded training decisions only."""
from pathlib import Path
import hashlib, json, shutil

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    records = {}
    for family, files in {
        'v20y_final_20260926': ['core.py','additive.py','v16_pipeline.py','v17_pipeline.py','v20y_model.py'],
        'massdream_rrsi_v2_20260926': ['learners.py'],
    }.items():
        for name in files:
            src = REPO/'repro_repo/work'/family/name
            dest = ROOT/'source/work'/family/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dest)
            records[str(dest.relative_to(ROOT))]={'original_path':str(src),'original_sha256':sha(src)}
    for name in ['distribution.py','recipe.json']:
        src=REPO/'T2_repro_kit/code'/name;dest=ROOT/'source/product'/name
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
        records[str(dest.relative_to(ROOT))]={'original_path':str(src),'original_sha256':sha(src)}
    record=json.loads((REPO/'research/overnight_20260930/data/parent_source/mdv2_recipe_provenance.json').read_text('utf-8'))
    (ROOT/'source/mdv2_recipe.json').write_text(json.dumps({'recipe':record['recipe'],'seed':record['seed']},indent=2)+'\n',encoding='utf-8')
    import numpy as np
    decisions={str(s):int(np.load(REPO/'T2_repro_kit/experts'/f'pred_{s}.npz')['selected_epochs']) for s in [260927,260928,260931,260932,260933,260934]}
    (ROOT/'source/expert_training_decisions.json').write_text(json.dumps({'source':'Original expert npz selected_epochs metadata, recorded before this restoration; no choice based on test error','epochs':decisions},indent=2)+'\n',encoding='utf-8')
    src=REPO/'repro_repo/work/structural_dream_20260927_r03_submission/EXPORT_RECEIPT.json'
    upstream=json.loads(src.read_text('utf-8'))
    epoch=next(v['selected_epochs'] for v in upstream['members'] if v['seed']==260927)
    (ROOT/'source/baseline_lineage.json').write_text(json.dumps({'original_product_export_receipt':str(src),'receipt_sha256':sha(src),'upstream_260927_epochs':epoch,'original_product_formula':'P = 0.5*M + 0.25*E260927_epoch290 + 0.25*E260928_epoch140; P exported at ten decimals','historical_baseline_recovery':'B = 2*P - 0.5*(E260927_epoch205 + E260928_epoch140)','actual_t2_formula':'Time = 0.5*B + 0.5*mean(original six experts)','limitation':'B was called MDV2 in older documents, but includes a historical expert-epoch difference; this restoration preserves that provenance without hidden labels'},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    p=ROOT/'source/work/massdream_rrsi_v2_20260926/learners.py'
    text=p.read_text('utf-8')
    old="    joint = module.IMQJointBasis().fit(train, np.log(y)).predict(evaluation)\n    log_time = module.PSplineTime().fit(train, np.log(y[:, 1])).predict_log(evaluation)"
    new="    joint_model = module.IMQJointBasis().fit(train, np.log(y))\n    time_model = module.PSplineTime().fit(train, np.log(y[:, 1]))\n    global _EXPORT_TEACHER_MODELS\n    _EXPORT_TEACHER_MODELS = (joint_model, time_model)\n    joint = joint_model.predict(evaluation)\n    log_time = time_model.predict_log(evaluation)"
    assert text.count(old)==1;text=text.replace(old,new)
    old="    return transform.decode(z), {'actual_epochs': epochs,"
    new="    global _EXPORT_NEURAL\n    _EXPORT_NEURAL = {'state_dict': {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, 'input_dim': x.shape[1], 'width': width, 'depth': depth}\n    return transform.decode(z), {'actual_epochs': epochs,"
    assert text.count(old)==1;text=text.replace(old,new)
    old="        tf = TargetTransform(effective_target).fit(y)\n        z = tf.encode(y)"
    new="        tf = TargetTransform(effective_target).fit(y)\n        global _EXPORT_PREPROCESSING\n        _EXPORT_PREPROCESSING = (rep, tf)\n        z = tf.encode(y)"
    assert text.count(old)==1;text=text.replace(old,new)
    p.write_text(text,encoding='utf-8')
    records[str(p.relative_to(ROOT))]['modification']='Capture fitted teacher objects, final neural state and train preprocessing; original training/inference operations retained'
    for k,v in records.items():v['restoration_sha256']=sha(ROOT/k)
    (ROOT/'SOURCE_PROVENANCE.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'prepared':str(ROOT),'original_expert_epochs':decisions},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
