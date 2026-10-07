"""Root review of one active graph mechanism and its weak absolute transfer."""
from pathlib import Path
import hashlib,json
from controller import read,save,now
from record_completed_reviews import record
ROOT=Path(__file__).resolve().parent
ARMS=['GMDH_R0_Flat','GMDH_R1_RawRetainingRecursion']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    evidence=[];lookup={}
    for arm in ARMS:
        for fold in ('dev0','dev1'):
            p=ROOT/'results'/f'{arm}_{fold}.json';r=read(p);job=read(ROOT/'jobs'/p.name)
            assert r['status']=='completed' and r['source_hash']=='b4f3dfd94b3cca91a9a000251acf9f27f8e2328b39234542faa9ee6c177e7e50'
            assert not r['outer_labels_used_for_selection'] and not r['official_scores_used_for_fit_calibration_or_reward']
            assert sha(r['model_path'])==r['model_sha256']
            for n,h in job['source_files'].items():assert sha(Path(job['source_directory'])/n)==h
            c=read(r['curves_path']);m=read(r['model_path']);stages={}
            for stage in ('selection','refit'):
                assert len(c[stage])==1 and c[stage][0]['stage']=='fixed_algorithm_rebuilt'
                row=c[stage][0];d=row['diagnostics']
                assert d['coefficient_rows']=='build_only; regularity trains topology, not coefficients'
                stages[stage]=dict(fit_Time_MAE=row['fit_time_mae'],selection_Time_MAE=row.get('selection_time_mae'),
                    chosen_regularity_MAE=d['chosen_regular_mae'],layers=[{k:l[k] for k in ('layer','candidates','retained','best_regular_mae')} for l in d['layers']])
            assert m['chosen'].startswith('L4_') if arm==ARMS[1] else m['chosen']=='affine'
            lookup[arm,fold]=r
            evidence.append(dict(job_id=r['job_id'],result_sha256=sha(p),curves_sha256=sha(r['curves_path']),
                model_sha256=r['model_sha256'],outer=r['metrics'],fit=r['train_metrics'],inner=r['selection_metrics'],
                matched_W07=r['parent_metrics'],settings=r['selected_settings'],seconds=r['seconds'],stages=stages))
    pairs=[]
    for f in ('dev0','dev1'):
        z,h=[lookup[a,f] for a in ARMS]
        assert h['metrics']['wmape_iron']==z['metrics']['wmape_iron']==h['parent_metrics']['wmape_iron']
        pairs.append(dict(fold=f,composed_minus_flat_score=h['metrics']['score']-z['metrics']['score'],
            composed_minus_W07_score=h['score_delta_vs_same_local_parent'],
            inner_Time_MAE=h['selection_metrics']['mae'][1],fit_Time_MAE=h['train_metrics']['mae'][1],
            outer_Time_MAE=h['metrics']['mae'][1],matched_W07_Time_MAE=h['parent_metrics']['mae'][1]))
    diagnosis=('Raw-access retention activates selected four-layer independent polynomial functions, and both reused-fold '
        'outer controls improve substantially over flat by0.68137173/0.54556582 local points. However fit Time MAE9.75510/9.99502 '
        'and outer9.88023/9.92537 are close and roughly double matched W074.83525/4.51941. This direct raw quadratic grammar '
        'starting point lacks competitive function fit, not merely overfitting or unexecuted compute. It remains1.95180/2.12585 '
        'local points below W07. Stop current recipe; do not scan width/depth/ridge/seed. No candidate or official gain. '
        'A possible next mechanism requires a physically meaningful multiplicative/log/rate function coordinate or legal strong '
        'prior, with completed-history coverage and exact controls, rather than more of this same raw polynomial capacity. '
        'Raw access and candidate opportunities/capacity co-vary. Regularity is used for training topology; internal query '
        'does not select any polynomial stage or epoch. Formal outer targets are final evaluation only; engineering outer NaN '
        'claim does not apply to the full formal worker. No universal model or noise-bound conclusion.')
    save(ROOT/'reviews/B17_RAW_POLYNOMIAL_ROOT_RESULT_REVIEW.json',dict(status='ROOT_REVIEWED_ACTIVE_GRAPH_WEAK_FIT_RECIPE_STOP',
        time=now(),source_hash=lookup[ARMS[0],'dev0']['source_hash'],evidence=evidence,control_comparisons=pairs,
        diagnosis=diagnosis,new_candidate=False,root_read_results_curves_source=True))
    record('raw_retaining_polynomial_two_fold','fit_internal_selected_polynomial_raw_access',ARMS,'reject_recipe',diagnosis,ARMS[1])
    plan=read(ROOT/'RESEARCH_PLAN.json');plan['B17_feedback']=diagnosis
    plan['current_structural_depth']='106 formal jobs completed/root reviewed; no new candidate. B17 active raw-retaining graph beats weak flat but loses full W07; current recipe STOP.'
    plan['latest_causal_followup']=dict(status='B17_COMPLETED_REJECTED_PHYSICAL_COORDINATE_HANDOFF_AUDIT',
        new_candidate=False,result_review='reviews/B17_RAW_POLYNOMIAL_ROOT_RESULT_REVIEW.json',
        next_stage='bounded source/history proposal only; no new training authorized after11')
    save(ROOT/'RESEARCH_PLAN.json',plan)
    sp=ROOT/'SUPERVISOR.txt';sp.write_text(now()+' 最新B17：106 formal全root审阅。完整raw保留递归真实4层服务，outer对flat +0.68137/+0.54557但W07 -1.95180/-2.12585，fit9.76/10.00s与outer9.88/9.93接近、均弱W07，当前配方STOP不扫宽深/ridge/seed。正在最后physical-coordinate历史/source提案审计，不是新训练/收益；11点后不新开。所有data/query/旧AI隔离及发布边界有效。\n'+sp.read_text('utf-8'),'utf-8')
    print(json.dumps(dict(reviewed=106,pairs=pairs,decision='reject_recipe')))
if __name__=='__main__':main()
