"""Read-only prelaunch gates over every frozen source/job/data role."""
from pathlib import Path
import ast
import numpy as np
from common import read,save,sha,verify_sources,fingerprint
ROOT=Path(__file__).resolve().parent
def run():
    session=read(ROOT/'SESSION.json');verify_sources(session)
    if not read(ROOT/'TINY_GATE.json')['passed'] or not read(ROOT/'CANONICAL_REPLAY_GATE.json')['passed']:raise ValueError('Prerequisite gate incomplete')
    identities=set();models=0;rows=[]
    for jp in session['teacher_jobs']:
        job=read(jp);z=np.load(job['context'],allow_pickle=False)
        if sha(job['context'])!=job['context_sha256']:raise ValueError('Teacher context hash changed')
        if set(z['fit_ids'].tolist()) & set(z['query_ids'].tolist()):raise ValueError('Query FIT role leakage')
        if any(k in z.files for k in ('selection_y','query_y','outer_y')):raise ValueError('Teacher query truth field')
        if fingerprint(dict(job=job['member_job'],fit_indices=z['fit_idx'].tolist(),data=session['dataset_sha256'],source=session['warm_source_sha256']))!=job['member_identity']:raise ValueError('Recipe/FIT identity differs')
        if job['member_identity'] in identities:raise ValueError('Duplicate planned model')
        identities.add(job['member_identity']);models+=not bool(job.get('reuse_weights'))
    for fold,plan in session['plans'].items():
        contexts=[np.load(r['context'],allow_pickle=False) for r in plan['raw_plans']]
        ownfit=set(contexts[0]['fit_ids'].tolist());ownselection=set(contexts[0]['query_ids'].tolist())
        outer=np.load(plan['outer_context'],allow_pickle=False)
        if 'selection_y' in outer.files or 'query_y' in outer.files:raise ValueError('Outer truth present')
        if ownfit&ownselection or ownfit|ownselection!=set(outer['fit_ids'].tolist()):raise ValueError('Nested current-fold partition incomplete')
        if (ownfit|ownselection)&set(outer['query_ids'].tolist()):raise ValueError('Outer query enters teacher')
        coverage={str(v):0 for v in ownfit}
        for z in contexts[1:]:
            if set(z['fit_ids'].tolist())|set(z['query_ids'].tolist())!=ownfit:raise ValueError('Calibration role leaves own FIT')
            for v in z['query_ids']:coverage[str(v)]+=1
        if set(coverage.values())!={1}:raise ValueError('Calibration exposure not exactly once')
        warm=plan['outer_warm'];meta=read(warm['metadata_path'])
        if sha(warm['checkpoint_path'])!=warm['checkpoint_sha256'] or sha(warm['metadata_path'])!=warm['metadata_sha256']:raise ValueError('Outer warm changed')
        if not np.array_equal(meta['fit_idx'],outer['fit_idx']) or meta['job']['id']!='pool_base_260975' or meta['job']['seed']!=260975 or meta['evaluation_labels_used'] is not False:raise ValueError('C063 initialization binding differs')
        rows.append(dict(fold=fold,inner_fit=len(ownfit),inner_selection=len(ownselection),outer_fit=len(outer['fit_ids']),outer_query=len(outer['query_ids']),role_gate=True))
    original=ast.parse((Path(session['snapshot'])/'warm_channel_coupling_original.py').read_text(encoding='utf-8'))
    adapted=ast.parse((Path(session['snapshot'])/'warm_channel_coupling_adapter.py').read_text(encoding='utf-8'))
    oldclasses=[ast.dump(n,include_attributes=False) for n in original.body if isinstance(n,ast.ClassDef)]
    newclasses=[ast.dump(n,include_attributes=False) for n in adapted.body if isinstance(n,ast.ClassDef)]
    if oldclasses!=newclasses:raise ValueError('Historical model class was changed')
    report=dict(passed=True,all_frozen_source_hashes_exact=True,teacher_contexts_without_query_truth=True,
        teacher_unique_member_models=len(identities),new_models=models,actual_outer_warm_reused=3,
        original_model_class_AST_exact=True,all_calibration_role_coverage_exact=True,roles=rows,
        long_training_started=(ROOT/'DRIVER.json').exists(),no_GPU=True,
        limited_scope='Minimal same-FIT equation-equivalent original-seed C063 control; not original858 diagnostics or official package reproduction')
    save(ROOT/'PRELAUNCH_GATE.json',report);print(report)
if __name__=='__main__':run()
