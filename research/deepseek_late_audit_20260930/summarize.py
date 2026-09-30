"""Separate cached-artifact validity, validation defects and actual fold-local evidence."""
from pathlib import Path
import json,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text('utf-8'))
def main():
    reports=[read(ROOT/f/'REPORT.json') for f in ('dev0','dev1','dev2')]
    pooled=[]
    for k in reports[0]['exact_direction']:
        vals=[next(r for r in f['exact_direction'] if r['k']==k['k']) for f in reports]
        pooled.append({'k':k['k'],'fold_wmape_iron':[v['wmape_iron'] for v in vals],
            'fold_score_changes':[v['score_change_iron_only_vs_k2p5'] for v in vals],
            'mean_fold_score_change':float(np.mean([v['score_change_iron_only_vs_k2p5'] for v in vals]))})
    result={'primary_exact_direction':pooled,'baseline_k2p5_fold_wmape':[f['baseline_k2p5_wmape_iron'] for f in reports],
        'matched_parent_exact_in_all_folds':all(f['canonical_local_parent_max_difference_tons']==0 for f in reports),
        'all_ancestors_fold_local':True,'validation_is_historically_reused_development_data':True,'official_score':None,
        'artifact_audit_sha256':hashlib.sha256((ROOT/'ARTIFACT_AUDIT.json').read_bytes()).hexdigest(),
        'findings':['The original strong model saw every local validation label; the old proxy overshoot result cannot be treated as validation evidence.',
            'Actual exact-direction k3.5 worsens two folds and improves one; it remains a risk candidate, not a validated improvement.',
            'V17 outputs and model file genuinely exist; high prediction correlation alone does not prove lack of useful residual information.',
            'Cached-output assembly and an algebraic identity alone do not establish learned model provenance; independent V20Y parameter predictions match the claimed Iron direction within 5e-10 tons.',
            'Iron-NN and lineB used the same full-data fitted parent, so their relative comparisons need correction; the large observed NN error still rejects only that tested recipe, not all Iron neural networks.',
            'Original W07b and the old combined ticket use test-batch mean correction and cached predictions. Newly generated combinations below use parameter inference and a fixed training-only correction.',
            'All reported Iron unit changes are tons; all duration changes are minutes.',
            'Best-score retention does not eliminate wasted submission slots or reproduction/compliance obligations.'],
        'updated_five_selection':['01_T2W07b_TrainCal_Rebuilt','02_deep_c238_Rebuilt','03_narrow_c41_Rebuilt','04_IronK3p5_Parameter_Rebuilt','05_IronK3p5_x_W07bTrainCal_Rebuilt'],
        'selection_reason':'Keep three Time alternatives and add one orthogonal Iron direction plus its joint test; do not spend three slots on near-identical k values.'}
    # Correct the existing neural cache comparison without doing another NN sweep.
    repo=ROOT.parents[1];ds=Path(r'D:\AI+钢铁1')
    protocol=read(repo/'research/overnight_20260930/data/protocol.json')
    nn=[]
    with np.load(repo/'research/overnight_20260930/data/dataset.npz') as dataset:y=dataset['y']
    for scope in ('iron','both'):
        for f in reports:
            va=np.array(protocol['splits'][f['fold']]['valid']);members=[];hashes={}
            for seed in (262401,262402,262403):
                p=ds/'research'/f'iron_nn_cache_{scope}_{f["fold"]}_{seed}.npz'
                with np.load(p) as z:members.append(z['iron'].copy())
                hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
            member=np.mean(members,axis=0);assert member.shape==(len(va),)
            w=float(np.sum(abs(y[va,0]-member))/y[va,0].sum())
            nn.append({'fold':f['fold'],'scope':scope,'member_wmape_iron':w,'correct_fold_local_parent_wmape_iron':f['baseline_k2p5_wmape_iron'],
                'member_error_ratio_to_correct_parent':w/f['baseline_k2p5_wmape_iron'],'archived_cache_sha256':hashes,
                'scope_limit':'One existing Time-feature recipe reused for Iron, not proof that all Iron neural models fail; concurrent shared Torch RNG in the original script.'})
    result['nn_recomparison_to_actual_local_parent']=nn
    (ROOT/'SUMMARY.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
