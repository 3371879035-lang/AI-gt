"""Compact label-free local evidence export and portable arithmetic verifier.

Export only after FEEDBACK exists and every selected job has a terminal result.
No model fit, publication, network request, raw dataset, or checkpoint copying.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
TERMINAL={'completed','failed','deadline_exceeded','cancelled','canceled'}
OMIT={'truth','labels','targets','y','x','train','test','validation_labels','sample_ids','train_predictions',
      'api_key','apikey','password','secret','access_token','refresh_token','authorization','credentials'}


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def ahash(a):
    a=np.ascontiguousarray(a)
    require(not a.dtype.hasobject,'Object arrays forbidden')
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def statistics(y,pred):
    y,pred=np.asarray(y,float),np.asarray(pred,float)
    require(y.ndim==2 and y.shape[1]==2 and y.shape==pred.shape and len(y)>0
        and np.isfinite(y).all() and np.isfinite(pred).all() and (y>0).all() and (pred>0).all(),'Invalid paired predictions')
    return dict(n=len(y),absolute_error_sum=np.abs(y-pred).sum(0).tolist(),absolute_target_sum=np.abs(y).sum(0).tolist())


def metric_from_stats(value):
    errors=np.asarray(value['absolute_error_sum'],float);denom=np.asarray(value['absolute_target_sum'],float)
    require(type(value['n']) is int and value['n']>0 and errors.shape==denom.shape==(2,)
        and np.isfinite(errors).all() and np.isfinite(denom).all() and (errors>=0).all() and (denom>0).all(),'Invalid sufficient statistics')
    wmape=errors/denom
    return dict(score=float(100-50*wmape.sum()),wmape_iron=float(wmape[0]),wmape_time=float(wmape[1]),n=value['n'])


def _safe(value,repo):
    """Redact data/credential fields and local absolute paths in policy prose."""
    if isinstance(value,dict):
        return {str(k):_safe(v,repo) for k,v in value.items() if str(k).lower() not in OMIT
                and not any(t in str(k).lower() for t in ('password','secret','api_key','access_token','refresh_token'))}
    if isinstance(value,list):return [_safe(v,repo) for v in value]
    if isinstance(value,str):
        value=value.replace(str(repo),'[repo]').replace(str(repo).replace('\\','/'),'[repo]')
        return re.sub(r'[A-Za-z]:[\\/][^\s"\n]*','[local-path]',value)
    return value


def _module(path):
    spec=importlib.util.spec_from_file_location('_v8_export_harness',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);return module


def _path(path,repo):
    path=Path(path)
    return path.resolve() if path.is_absolute() else (repo/path).resolve()


def _git(repo):
    try:return subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):return None


def export_run(run,destination,*,harness=None,policy_update=None):
    """Authenticate private local evidence, then emit only an explicit allowlist."""
    run=Path(run).resolve();destination=Path(destination).resolve()
    require(not destination.exists(),'Destination already exists')
    h=harness or _module(HERE/'trials_v2.py')
    manifest=h.verify(run);repo=Path(manifest['repo']).resolve()
    require((run/'FEEDBACK.json').is_file(),'Completed feedback required')
    jobs={j['id']:j for j in manifest['spec']['jobs']};selected=manifest['selected_job_ids']
    require(len(set(selected))==len(selected) and set(selected)<=set(jobs),'Invalid selected jobs')
    results={}
    for ident in selected:
        require(re.fullmatch(r'[A-Za-z0-9_-]+',ident) is not None,'Unsafe job ID')
        path=run/'jobs'/ident/'result.json'
        require(path.is_file(),'Selected job lacks terminal result')
        result=read(path)
        require(result['status'] in TERMINAL,'Selected job is not terminal')
        require(result['id']==ident and result['proposal']==jobs[ident]
            and result['manifest_sha256']==sha(run/'MANIFEST.json'),'Result binding mismatch')
        results[ident]=result
    feedback=h.analyze(run)
    observed={r['id']:r for r in feedback['rows']}
    require(set(observed)==set(selected),'Feedback selection mismatch')
    bundles={fold:h.load_baseline(repo,fold) for fold in {jobs[i]['fold'] for i in selected}}
    predictions={};export_arrays={};entries=[]
    for ident in selected:
        result=results[ident];job=jobs[ident];row=observed[ident];bundle=bundles[job['fold']]
        require(row['status']==result['status'],'Feedback status mismatch')
        entry={k:row[k] for k in ('id','fold','seed','status','deployment','mechanism_control','seconds',
            'actual_fit_count','actual_fit_count_is_lower_bound') if k in row}
        entry.update(hypothesis=job.get('hypothesis'),recipe=_safe(job['recipe'],repo),
            result_sha256=sha(run/'jobs'/ident/'result.json'),evidence_group=bundle['protocol']['evidence_group'])
        learner=result.get('learner',{})
        curves={}
        for scope,values in (('learner',learner),('inner',learner.get('inner',{}))):
            if isinstance(values,dict):
                for key in ('curve','inner_curve','residual_curve'):
                    if isinstance(values.get(key),list) and values[key]:curves[scope+'/'+key]=_safe(values[key],repo)
        entry['curves']=curves or None
        for key in ('gap','gap_basis','training_metrics'):
            if key in row:entry[key]=row[key]
        if result['status']=='completed':
            path=run/'jobs'/ident/'prediction.npz'
            require(sha(path)==result['prediction_sha256'],'Prediction hash mismatch')
            with np.load(path,allow_pickle=False) as z:
                require(np.array_equal(z['valid'],bundle['valid']),'Validation row identity mismatch')
                arrays={k:np.asarray(z[k],float).copy() for k in ('raw','deployed')}
            arrays['baseline']=np.asarray(bundle['strong'],float).copy()
            y=bundle['y'][bundle['valid']]
            stats={k:statistics(y,a) for k,a in arrays.items()}
            metrics={k:metric_from_stats(v) for k,v in stats.items()}
            require(metrics['deployed']==row['metrics'] and metrics['baseline']==row['strong_metrics'],'Recorded score differs from private recomputation')
            delta=metrics['deployed']['score']-metrics['baseline']['score']
            require(abs(delta-row['delta_strong'])<=1e-12,'Paired score mismatch')
            entry.update(statistics=stats,metrics=metrics,delta_strong=delta,delta_parent=None,
                validation_rows_sha256=ahash(np.asarray(bundle['valid'])),
                private_validation_labels_sha256=ahash(y),original_prediction_sha256=result['prediction_sha256'])
            predictions[ident]=arrays['deployed'];export_arrays[ident]=arrays
        entries.append(entry)
    for entry in entries:
        if entry['status']!='completed':continue
        ident=entry['id'];job=jobs[ident];bundle=bundles[job['fold']]
        parent_id=job.get('mechanism_control');parent=predictions.get(parent_id)
        if parent is not None:
            other=jobs[parent_id]
            require(all(job.get(k)==other.get(k) for k in ('fold','seed','deployment')),'Cross-context parent forbidden')
        if job.get('historical_parent'):
            parent=h.historical_parent(job,bundle,repo,{})
        if parent is not None:
            export_arrays[ident]['parent']=parent
            value=statistics(bundle['y'][bundle['valid']],parent)
            entry['statistics']['parent']=value;entry['metrics']['parent']=metric_from_stats(value)
            entry['delta_parent']=entry['metrics']['deployed']['score']-entry['metrics']['parent']['score']
            require(observed[ident]['delta_parent'] is not None and abs(entry['delta_parent']-observed[ident]['delta_parent'])<=1e-12,'Recorded parent difference mismatch')
    h.verify(run)
    destination.mkdir(parents=True,exist_ok=False)
    for ident,arrays in export_arrays.items():
        path=destination/'predictions'/f'{ident}.npz';path.parent.mkdir(exist_ok=True)
        with path.open('xb') as stream:np.savez_compressed(stream,**arrays)
    documents={}
    for name,key in (('proposal','proposal_path'),('selection','selection_path')):
        path=_path(manifest['spec'][key],repo)
        value=read(path);write(destination/'documents'/f'{name}.json',_safe(value,repo));documents[name]=dict(original_sha256=sha(path),redacted=True)
        if name=='selection' and value.get('policy_output_path'):
            output=_path(value['policy_output_path'],repo)
            require(sha(output)==value['policy_output_sha256'],'Policy output hash mismatch')
            write(destination/'documents'/'policy_selection.json',_safe(read(output),repo))
            documents['policy_selection']=dict(original_sha256=sha(output),redacted=True)
    if policy_update is not None:
        path=Path(policy_update).resolve();value=read(path)
        write(destination/'documents'/'policy_update.json',_safe(value,repo))
        documents['policy_update']=dict(original_sha256=sha(path),redacted=True,
            validation='Preserved post-feedback document; semantic policy transition is not independently rerun by this exporter')
    source_files={}
    for original,digest in manifest['input_sha256'].items():
        path=Path(original).resolve()
        if path.suffix!='.py' or not path.is_relative_to(repo):continue
        require(sha(path)==digest,'Source changed during export')
        relative=path.relative_to(repo).as_posix();target=destination/'source'/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        require(sha(target)==digest,'Source changed while copying')
        source_files[relative]=digest
    for entry in entries:
        if entry['status']=='completed':entry['export_prediction_sha256']=sha(destination/'predictions'/f"{entry['id']}.npz")
    report=dict(schema_version=1,run_name=run.name,git_commit=_git(repo),jobs=entries,
        selected_job_ids=selected,unselected_job_ids=sorted(set(jobs)-set(selected)),documents=documents,source_files=source_files,
        source_manifest_sha256=sha(run/'MANIFEST.json'),original_feedback_sha256=sha(run/'FEEDBACK.json'),
        fit_accounting={k:feedback[k] for k in ('fit_jobs_started','actual_inner_fits','actual_inner_fit_count_is_exact',
            'actual_inner_fit_count_unknown','actual_inner_fit_count_lower_bound_jobs') if k in feedback},
        budget={k:manifest[k] for k in ('selected_fit_job_count','prior_fit_jobs','max_fit_jobs','deadline') if k in manifest},
        official_score_used=False,test_data_included=False,validation_labels_included=False,
        verification_scope='hashes_and_aggregate_score_arithmetic',
        limitation='Private exporter authenticates predictions against local validation labels. Portable verification checks hashes and aggregate arithmetic, not prediction-versus-hidden-label correctness. Historically reused development is not independent confirmation. Engineering failures are not model scores.')
    write(destination/'EVIDENCE.json',report)
    shutil.copyfile(Path(__file__),destination/'verify_evidence.py')
    files={p.relative_to(destination).as_posix():sha(p) for p in destination.rglob('*') if p.is_file()}
    write(destination/'HASH_MANIFEST.json',dict(schema_version=1,files=files))
    verify_archive(destination)
    return report


def verify_archive(directory):
    """No repository or labels needed; verify only the stated portable scope."""
    root=Path(directory).resolve();manifest=read(root/'HASH_MANIFEST.json')
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    require(actual==set(manifest['files'])|{'HASH_MANIFEST.json'},'Unexpected/missing archive files')
    for relative,digest in manifest['files'].items():
        pure=PurePosixPath(relative);path=(root/relative).resolve()
        require(not pure.is_absolute() and '..' not in pure.parts and path.is_relative_to(root),'Archive path traversal')
        require(path.is_file() and sha(path)==digest,'Archive hash mismatch: '+relative)
    report=read(root/'EVIDENCE.json');completed=0
    for relative,digest in report['source_files'].items():
        path=(root/'source'/relative).resolve()
        require(path.is_relative_to(root/'source') and sha(path)==digest,'Archived source receipt mismatch')
    for row in report['jobs']:
        require(row['status'] in TERMINAL,'Nonterminal archived job')
        if row['status']!='completed':
            require('statistics' not in row and 'metrics' not in row,'Failed execution cannot have a model score')
            continue
        completed+=1
        path=root/'predictions'/f"{row['id']}.npz"
        require(sha(path)==row['export_prediction_sha256'],'Prediction hash mismatch')
        with np.load(path,allow_pickle=False) as z:
            require(set(z.files)==set(row['statistics']) and set(z.files)<={'raw','deployed','baseline','parent'},'Forbidden prediction array fields')
            for name in z.files:
                require(z[name].shape==(row['statistics'][name]['n'],2) and np.isfinite(z[name]).all() and (z[name]>0).all(),'Invalid archived prediction')
        metrics={k:metric_from_stats(v) for k,v in row['statistics'].items()}
        require(metrics==row['metrics'],'Aggregate metric arithmetic mismatch')
        require(abs(metrics['deployed']['score']-metrics['baseline']['score']-row['delta_strong'])<=1e-12,'Baseline delta mismatch')
        if 'parent' in metrics:require(abs(metrics['deployed']['score']-metrics['parent']['score']-row['delta_parent'])<=1e-12,'Parent delta mismatch')
    return dict(status='verified',completed_jobs=completed,total_jobs=len(report['jobs']),scope=report['verification_scope'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('export','verify'));parser.add_argument('--run',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--policy-update',type=Path,help='Optional post-feedback policy document; preserved with a hash, not semantically replayed')
    args=parser.parse_args()
    if args.action=='export':
        parser.error('export requires --run') if args.run is None else None
        result=export_run(args.run,args.output,policy_update=args.policy_update)
        print(json.dumps(dict(output=str(args.output),jobs=len(result['jobs']),scope=result['verification_scope'])))
    else:print(json.dumps(verify_archive(args.output)))

if __name__=='__main__':main()
