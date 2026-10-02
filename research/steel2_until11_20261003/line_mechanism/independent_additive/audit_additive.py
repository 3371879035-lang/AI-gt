"""Read-only historical graph/result audit; writes only this owned directory."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[2]
SESSION=HERE.parents[1]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text('utf-8'))
def binding(path):return dict(path=str(path),sha256=sha(path))

def main():
    descriptions={
      '20261002_until22/tensor_anova.py':'Order1: target-specific learned per-field GELU maps, fit-anchored numerical raw+8ramps and nominal packets; outputs sum over fields. Time uses predeclared10-field mask, Iron all22. No cross-field interactions in order1. AdamW end-to-end physical L1. No convex head elimination; no explicit separate raw output bypass.',
      '20261002_until22/edge_function_models.py':'CompositionFalse: independent additive fixed nine-grid Gaussian RBF channels plus explicit raw linear readout. RBF grid/width fixed, only coefficients learn. CompositionTrue introduces dense nonlinear cross-field composition. AdamW physical L1.',
      '20261002_until22/projection_ridge_response.py':'Additive_axes has fixed canonical directions and fixed RBF basis plus learned raw linear output. Learned_projection changes cross-field ridge directions. Exp/log prediction, AdamW; not target-native additive variable projection.',
      '20261001_until20/direct_spline_factors.py':'Rank0: fixed fit-X cubic quantile splines, learned additive coefficients, log-Time exp response; selects parent mixtures including zero. No learned spline basis; parent identity is not independent-model success.',
      '20261003_until11/line_history/history_models.py':'Surface additive arm: fixed fit-X centered/scaled raw+four hinges and nominal offsets, exp log-target decoder; pair gates zero. Learned coefficient surface only. Other surface arms add twelve pair tensors.',
      '20261003_until11/line_history/child/pressure_lad_child.py':'Independent convex smooth physical LAD IRLS/backtracking with fixed raw+four hinges and orthogonal pair tensors. Basis and knots fixed. Actual objective acceptance is old coverage, not globally new.',
      '20261002_structural_reset/typed_additive_pc.py':'Fixed numeric raw/tanh/z2/(1+z2) additive coefficient term plus nominal offset AND grouped dense Attention hidden coupling. DirectControl removes PC steps but not Attention coupling; not a pure independent learned NAM control.',
      '20261002_until22/warm_convex_readout.py':'Convex physical LAD heads on lawful frozen13 warm-member hidden representations, capped ADMM and member aggregation. No independent per-field basis adaptation.',
      '20261002_until22/rational_equation.py':'Independent static rational/polynomial equations solved by weighted exact LAD and fit-objective backtracking; nonlinear denominator is cross-field, basis fixed. Acceptance+exact LP covered but not additive learned internal maps.',
    }
    sources=[dict(**binding(RESEARCH/rel),graph=desc) for rel,desc in descriptions.items()]
    steel1=Path('D:/AI+钢铁/research/bold_search_20261002')
    for rel,desc in (
      ('numerical_embedding_v28/model.py','Learned feature-specific frequency maps are covered; flattened embeddings always feed a dense cross-field MLP/attention, so this is not additive output.'),
      ('hinge_origin_v8/hinge_model.py','Fit-only adaptive mirrored hinge growth and hierarchical deletion with exact ridge refits already covered. Max order3 includes cross-field products; objective log squared risk, not native LAD variable projection.')):
      sources.append(dict(**binding(steel1/rel),graph=desc))
    criteria=[(RESEARCH/'20261002_until22',lambda v:v.get('module') in ('tensor_anova.py','edge_function_models.py','projection_ridge_response.py')),
      (SESSION,lambda v:v.get('module') in ('history_models.py','pressure_lad_child.py')),
      (RESEARCH/'20261002_structural_reset/batch2_typed_additive',lambda v:v.get('module')=='typed_additive_pc.py')]
    records=[]
    for root,keep in criteria:
      for rp in sorted((root/'results').glob('*.json')):
        r=read(rp)
        if not keep(r):continue
        jp=root/'jobs'/rp.name;j=read(jp)
        checked=[]
        for name,expected in j['source_files'].items():
          p=Path(j['source_directory'])/name;actual=sha(p)
          if actual!=expected:raise AssertionError('Frozen source hash mismatch '+str(p))
          checked.append(dict(**binding(p),expected_sha256=expected))
        if r['source_hash']!=j['source_hash']:raise AssertionError('Result/job source differs')
        cp=Path(r['curves_path']);c=read(cp);s=c['selection'];f=c['refit']
        if r.get('model_sha256') and sha(r['model_path'])!=r['model_sha256']:raise AssertionError('Model digest differs')
        records.append(dict(job_id=r['job_id'],status=r['status'],module=r['module'],config=r['config'],source_hash=r['source_hash'],
          result=binding(rp),job=binding(jp),source_bindings=checked,curves=binding(cp),
          model=binding(r['model_path']),model_expected_sha256=r.get('model_sha256'),
          delta_vs_W07=r.get('score_delta_vs_same_local_parent'),fit_metrics=r['train_metrics'],inner_metrics=r['selection_metrics'],outer_metrics=r['metrics'],
          settings=r['selected_settings'],selection_first=s[0],selection_last={k:v for k,v in s[-1].items() if not isinstance(v,dict)},refit_last={k:v for k,v in f[-1].items() if not isinstance(v,dict)},
          query_labels_used_for_fit=False))
    # Old spline worker uses a different schema: keep that explicit.
    old=RESEARCH/'20261001_until20'
    for rp in sorted((old/'results').glob('S2_C04[123]_*.json')):
      r=read(rp);cp=Path(r['curves_path']);c=read(cp)
      jp=old/'jobs'/(r['job_id']+'.json');j=read(jp);checked=[]
      if j['source_hash']!=r['source_hash']:raise AssertionError('Old spline aggregate differs')
      for name,expected in j['source_files'].items():
        sp=Path(j['source_dir'])/name
        if sha(sp)!=expected:raise AssertionError('Old spline source differs '+str(sp))
        checked.append(dict(**binding(sp),expected_sha256=expected))
      records.append(dict(job_id=r['job_id']+'__'+r['split'],status=r['status'],family=r['family'],
        result=binding(rp),curves=binding(cp),job=binding(jp),source_bindings=checked,source_hash=r['source_hash'],
        metrics=r['metrics'],settings=r['selected_settings'],selection_first=c['selection'][0],selection_last=c['selection'][-1],
        source_binding_note='Old job manifest and exact frozen files checked; source aggregate in result/job matches.'))
    report=dict(status='AUDITED_NOT_A_NEW_ADDITIVE_ORIGIN',source= binding(Path(__file__)),sources=sources,records=records,
      conclusions=[
      'Independent learned additive field functions were actually completed in E251. Raw linear bypass is already explicit in E212 and cannot establish new direction.',
      'E250 versus E251 isolates adding CP pair/triple terms, not readout convergence. Additive selected fit/inner/outer all poor; this is adverse structural evidence but not a mathematical expressivity lower bound.',
      'Physical exact-LAD elimination of an independently learned additive internal basis plus actual fit-risk accepted basis updates was not found in these personally read sources. General exact-LAD heads and risk acceptance are separately covered.',
      'No implementation authorization is inferred merely from this gap. Bound a fit-only globally solved old additive function-space diagnostic before proposing another recipe.',
      'No irreducible-noise inference; current B13 dense memorization and additive underfit can coexist.'],
      candidate_source_ready=False,engineering_tests=False,bounded_worker_smoke=False,formal_training_started=False)
    (HERE/'HISTORY_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
    print(json.dumps(dict(status=report['status'],source_count=len(sources),completed_records=len(records),report_sha256=sha(HERE/'HISTORY_AUDIT.json'))))

if __name__=='__main__':main()
