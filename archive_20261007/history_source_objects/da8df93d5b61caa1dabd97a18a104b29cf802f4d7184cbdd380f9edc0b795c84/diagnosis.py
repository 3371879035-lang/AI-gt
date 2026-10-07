"""Descriptive R23 diagnostics: outer-training MDV2 OOF only, no fit or selection claim."""
from pathlib import Path
import hashlib, itertools, json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'work/v20y_final_20260926'))
import core

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ahash(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
def stat(r):
    return dict(n=len(r), median=float(np.median(r)), mean=float(np.mean(r)),
                mae=float(np.abs(r).mean()), positive=float((r>0).mean()))
def analyze(x,r,names):
    bins=[]; univ=[]; pairs=[]
    for j,name in enumerate(names):
        q=np.unique(np.quantile(x[:,j],[.25,.5,.75])); b=np.searchsorted(q,x[:,j],side='right')
        if len(np.unique(x[:,j]))==2: b=(x[:,j]>np.min(x[:,j])).astype(int)
        bins.append(b)
        cells=[dict(bin=int(k),**stat(r[b==k])) for k in np.unique(b)]
        univ.append(dict(feature=name, thresholds=q.tolist(),cells=cells,
                         median_range=max(c['median'] for c in cells)-min(c['median'] for c in cells)))
    # Median split 2x2 interaction contrast. This is descriptive, selected among 231 pairs.
    for i,j in itertools.combinations(range(len(names)),2):
        a=(x[:,i]>np.median(x[:,i])).astype(int); b=(x[:,j]>np.median(x[:,j])).astype(int)
        cells=[stat(r[(a==u)&(b==v)]) if np.sum((a==u)&(b==v)) else None for u,v in [(0,0),(0,1),(1,0),(1,1)]]
        if any(c is None or c['n']<40 for c in cells):continue
        contrast=cells[0]['median']-cells[1]['median']-cells[2]['median']+cells[3]['median']
        pairs.append(dict(features=[names[i],names[j]],contrast=contrast,cells=cells))
    return dict(residual=stat(r), univariate=univ, pair_contrasts=pairs)

def main():
    data=core.read_train(ROOT/'work/v20y_final_20260926/data'); names=list(core.ALL_FEATURES)
    tp=ROOT/'work/agent_dream_20260927_v6/teachers/PROTOCOL.json'; proto=json.loads(tp.read_text('utf8'))
    sources=[tp,ROOT/'work/v20y_final_20260926/core.py',Path(__file__)]
    sources+=list((ROOT/'work/v20y_final_20260926/data').glob('train_*.csv'))
    report=dict(boundary='Per-fold outer-training descriptive MDV2 Time OOF residuals. Not Product or mixture errors. Each calculation excludes its own outer validation rows; another fold training set may contain those rows, so proposal discovery is not globally held out from either historical development fold.', folds={},source_sha256={})
    rows_by_fold={k:np.asarray(v,int) for k,v in proto['folds'].items()}
    overlap=np.intersect1d(*rows_by_fold.values()); report['overlapping_train_rows']=len(overlap)
    for fold,rows in rows_by_fold.items():
        path=ROOT/f'work/agent_dream_20260927_v6/teachers/packs/{fold}_260927.npz'; sources.append(path)
        pack=np.load(path); assert np.array_equal(rows,pack['outer_rows'])
        outerp=ROOT/f'work/agent_dream_20260927_v6/evidence/{fold}/PROTOCOL.json'; sources.append(outerp)
        outer=json.loads(outerp.read_text('utf8'))['fold']; assert not set(rows)&set(outer['valid'])
        x=data.iloc[rows][names].to_numpy(float); y=data.iloc[rows]['tap_time_len'].to_numpy(float)
        pred=pack['full_oof']; r=y-pred; assert np.isfinite(r).all()
        entry=analyze(x,r,names); entry['row_sha256']=ahash(rows);entry['x_sha256']=ahash(x);entry['time_y_sha256']=ahash(y);entry['oof_sha256']=ahash(pred)
        own=~np.isin(rows,overlap)
        entry['nonoverlap_description']=analyze(x[own],r[own],names)
        entry['nonoverlap_description']['caveat']='Rows disjoint, but teachers share data; this is still not independent replication.'
        report['folds'][fold]=entry
    a,b=[report['folds'][k] for k in ('dev0','dev1')]
    bp={tuple(p['features']):p for p in b['pair_contrasts']}
    agree=[]
    for p in a['pair_contrasts']:
        q=bp.get(tuple(p['features']))
        if q and p['contrast']*q['contrast']>0:
            agree.append(dict(features=p['features'],dev0=p['contrast'],dev1=q['contrast'],minimum_abs=min(abs(p['contrast']),abs(q['contrast']))))
    report['largest_same_sign_pair_contrasts']=sorted(agree,key=lambda z:-z['minimum_abs'])[:20]
    history=['agent_dream_20260927_v2/REPORT.md','agent_dream_20260927_v3/REPORT.md',
             'agent_dream_20260927_v4/REPORT.md','agent_dream_20260927_v5/REPORT.md',
             'agent_dream_20260927_v6/REPORT.md','agent_dream_20260927_v6/NEXT_RESEARCH_REVIEW.md',
             'mechanism_grammar_replay_20260924/REPORT.md',
             'structural_dream_20260927_r12_roots/CANDIDATES.json',
             'structural_dream_20260927_r13_children/CANDIDATES.json',
             'structural_dream_20260927_r12_roots/memory.py',
             'structural_dream_20260927_r14_graph/neural.py',
             'structural_dream_20260927_r21_interaction_attention/neural.py',
             'overnight_dream_20260927/neural.py']
    sources += [ROOT/'work'/p for p in history]
    report['source_sha256']={p.relative_to(ROOT).as_posix():sha(p) for p in sources}
    report['candidate_hypotheses']=[
        dict(id='omitted_relation_product_child',parent='ProductAugmented R03',strength='descriptive weak discovery',
             hypothesis='Three omitted relation channels may capture residual structure missing from the ten-feature Product expert.',
             add_features=['furnace_top_temp_avg','pig','consumption','fuel_rate'],
             add_pairs=[['furnace_top_temp_avg','furnace_throat_temp'],['pig','consumption'],['hot_air_temp','fuel_rate']],
             distinction='Existing-family descendant, not a new structural family. Older all-pair spline and symbolic/projection families already express general pairwise relations; this is a specific omitted-input relation test.',
             control='Expanded 14-input Product with old three pairs only, same seed/stop/training deployment.',
             falsifier='No improvement over expanded-univariate control, or improvement only in training/one development fold; then omitted pair explanation is unsupported.'),
        dict(id='typed_relation_attention',parent='ProductAugmented plus relation-sum child; Attention lineage R04/R14',strength='mechanism exploration',
             hypothesis='A relation token retaining both factors, product and disparity can condition one pair on another; scalar product tokens discard factor identity.',
             representation='For each declared pair use [z_i,z_j,z_i*z_j,(z_i-z_j)^2] and pair identity before cross-pair Attention.',
             distinction='Night/R04 already append standardized scalar products as tokens. New typed vector relation tokens must retain factor/disparity channels; scalar new-product tokens alone are a duplicate.',
             control='Same typed tokens/embedding/readout with additive or mean pooling, alongside Product pair-sum. Report parameter and compute differences.',
             falsifier='If same-token non-Attention pooling matches or beats it, Attention-specific explanation fails even if new inputs help.'),
        dict(id='independent_dual_target_relation_root',parent=None,strength='weak protected independent starting point',
             hypothesis='Direct dual-target relation-token learning may avoid inherited teacher mismatch and fixed ten-feature restriction.',
             distinction='Independent training root with no teacher, baseline prediction input or mixture; shares typed-relation mechanism with the preceding child, so not a separate novel mechanism. Older dense shared/private heads and raw-feature Attention roots were already tested.',
             control='Direct dual-target same-token sum pooling and target-isolated scores; full replacement deployment.',
             falsifier='Both training and development remain poor after complete initial fit, or gains disappear against same-token pooling; do not disguise poor independent accuracy by shrinking mixture weight.'),
        dict(id='empirical_support_projection',parent='R21 anchored Attention / R14 unprojected Attention',strength='deferred mechanism hypothesis',
             hypothesis='Remove correction functions already explained on training support rather than subtracting single-axis off-support evaluations.',
             representation='Freeze a train-only low-rank additive basis B. Correction = g(x)-B(x) pinv(B(train)) g(train); preserve gradient through g(train) and deployment reference rows.',
             distinction='R21 cancels reference-axis functions at zero; this projects on empirical training rows. Older reports suggest orthogonal residuals but reviewed runnable code does not implement this empirical projection. This is not global independence.',
             control='Same R14 correction and basis/reference rows, projection on/off; retain R21 as historical mechanism parent.',
             falsifier='No matched generalization improvement or numerical instability/large projection cancellation; do not expand basis or scan ranks from outer scores.')]
    out=HERE/'DIAGNOSIS.json';out.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(json.dumps(dict(overlap=len(overlap),top_pairs=report['largest_same_sign_pair_contrasts'][:12],
        top_univ={f:sorted(v['univariate'],key=lambda z:-z['median_range'])[:5] for f,v in report['folds'].items()}),ensure_ascii=False))

if __name__=='__main__':main()
