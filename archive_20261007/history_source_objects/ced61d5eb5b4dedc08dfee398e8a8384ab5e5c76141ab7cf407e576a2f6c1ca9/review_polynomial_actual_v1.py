"""Root actual mechanism review: global baseline prematurely suppresses recursion."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
ROOT=Path(__file__).resolve().parent
D=ROOT/'line_mechanism/constructive_polynomial'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    actual=json.loads((D/'ACTUAL_COMPACT.json').read_text('utf-8'))
    assert actual['status']=='PASS_ACTUAL_WORKER_NOT_FORMAL_FROZEN'
    assert actual['module_sha256']==sha(D/'gmdh_model.py')
    assert actual['helper_sha256']==sha(D/'actual_engineering.py')
    assert not actual['outer_y_decoded'] and not actual['outer_metrics_computed']
    for arm,item in actual['arms'].items():
        assert sha(D/(arm+'_ACTUAL_MODEL.json'))==item['model_sha256']
        assert sha(D/(arm+'_ACTUAL_CURVES.json'))==item['curve_sha256']
        c=json.loads((D/(arm+'_ACTUAL_CURVES.json')).read_text('utf-8'))
        assert not c['outer_labels_used_for_selection']
        for stage in ('selection','refit'):
            assert item[stage+'_graph']['chosen']=='affine'
            assert len(item[stage+'_graph']['layers'])==1
        assert item['same_process_cold_bitwise'] and item['fresh_process_cold_bitwise']
    diagnosis=('Real direct-Time build/regularity algorithm ran both selection and independent refit, '
      'with2 same/fresh coldloads passing and outer target values stillNaN. Flat and composed are '
      'identical predictors: both choose all-field affine and stop after the first bivariate layer. '
      'Selection first-layer best13.30170s cannot beat global affine11.45453s; refit13.39593 versus11.35183s. '
      'This particular termination criterion blocks combining limited two-input primitives into a '
      'multi-input function whenever a global affine baseline already wins. It is actual recursion '
      'inertness, not evidence a deeper polynomial graph was trained and failed. The served baseline '
      'must remain eligible, but expansion progress can be compared to the preceding polynomial layer '
      'while served-function selection remains the global minimum. This changes topology-progress '
      'supervision, not width/depth/seed/ridge; it has no guaranteed benefit. Do not formally repeatv1.')
    out=dict(status='ROOT_READ_ACTUAL_FIRST_LAYER_SUPPRESSION_DIAGNOSED_CHILD_SOURCE_ONLY',
      time=datetime.now(timezone.utc).isoformat(),actual_sha256=sha(D/'ACTUAL_COMPACT.json'),
      source_sha256=actual['module_sha256'],actual_evidence=actual,
      diagnosis=diagnosis,formal_jobs_added=0,new_candidate=False,outer_scored=False,
      current_parent_recipe_w07_retained=True,
      source_child='line_mechanism/constructive_polynomial/recursion_boundary',
      child_actual_training_authorized=False,
      child_required='Source/tests root read; same budget and exactflat firstlayer. Child allows first layer and stops subsequent expansion by predecessor polynomial-layer improvement, independently of the global served baseline.')
    (ROOT/'reviews/POLYNOMIAL_ACTUAL_V1_ROOT_REVIEW.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n','utf-8')
    p=ROOT/'RESEARCH_PLAN.json';plan=json.loads(p.read_text('utf-8'))
    plan['latest_causal_followup']=dict(status='POLYNOMIAL_V1_RECURSION_INERT_CHILD_STOP_BOUNDARY_SOURCE_TESTS',
       next_directory=out['source_child'],stage='source_and_synthetic_only',new_candidate=False,
       actual_parent_review='reviews/POLYNOMIAL_ACTUAL_V1_ROOT_REVIEW.json',formal_jobs_added=0)
    plan['constructive_polynomial_feedback']=diagnosis
    p.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n','utf-8')
    sp=ROOT/'SUPERVISOR.txt';line=f"{out['time']} 最新polynomial真实工程：root读original worker两arm selection→refit及曲线/hash，.8197s/两same+fresh冷加载PASS、outery仍NaN未解码不评分。但flat/composed均只layer1选全field affine、inner11.79056s，best二元primitive13.30比全field affine11.45劣使递归根本不启动；不是已训练深composition负证据。新recursion_boundary child仅source/tests：扩展比较前一polynomial层、served仍global baseline/所有层最小；相同8/4/ridge/split/coef并flat精确控制。v1全byte保留、不正式重跑，child source/tests root亲读再actual，仍102 formal无候选。\n"
    sp.write_text(line+sp.read_text('utf-8'),'utf-8')
    print(json.dumps(dict(status=out['status'],formal_added=0,outer_scored=False)))
if __name__=='__main__':main()
