"""Read-only completed-history audit. No model fitting or dataset label access."""
from pathlib import Path
import json, hashlib, re

OUT=Path(__file__).resolve().parent
STEEL2=Path('D:/AI+钢铁2/research')
OLD=STEEL2/'20261002_until22'
EARLY=STEEL2/'20261001_until20'
STEEL1=Path('D:/AI+钢铁/research/bold_search_20261002')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text('utf-8-sig'))
def binding(p): return dict(path=str(p),sha256=sha(p))

def curve_summary(path):
    c=read(path); out={}
    for stage in ('selection','refit'):
        if stage not in c: continue
        rows=c[stage]; items=[]
        for row in rows:
            for field in ('fit_optimizer_traces','laplace_map_traces'):
                for tr in row.get(field,[]):
                    trace=tr.get('optimizer_trace',tr.get('trace',[]))
                    items.append(dict(kind=field,target=tr.get('target'),first=trace[:1],last=trace[-2:],
                                      kernel_theta=tr.get('kernel_theta',tr.get('covariance_parameters_unchanged'))))
            for field in ('map_trace','fit_optimizer_trace'):
                if row.get(field):items.append(dict(kind=field,first=row[field][:1],last=row[field][-2:]))
        out[stage]=items
    return out

def main():
    selected={'interaction_gp.py','gaussian_models.py','centered_gp.py','laplace_kernel.py',
              'expert_residual_gp.py','rational_equation.py','agop_feature_machine.py',
              'warm_convex_readout.py','kernel_residual.py','center_scale_residual.py'}
    jobs=[]; sources={}; issues=[]
    for root in (OLD,EARLY):
        for jp in sorted((root/'jobs').glob('*.json')):
            j=read(jp)
            module=j.get('module',j.get('config',{}).get('module'))
            if module is None and j.get('family') in ('kernel_residual','center_scale_residual'):
                module=j['family']+'.py'
            if module not in selected:continue
            jobid=j.get('job_id',jp.stem)
            rp=root/'results'/(jobid+'.json')
            rps=[rp] if rp.exists() else sorted((root/'results').glob(jobid+'__dev*.json'))
            if not rps:continue
            src=Path(j.get('source_directory',j.get('source_dir',j.get('snapshot',''))))
            files=j.get('source_files',{})
            checks=[]
            for name,digest in files.items():
                p=src/name
                ok=p.exists() and sha(p)==digest
                checks.append(dict(path=str(p),expected=digest,actual=sha(p) if p.exists() else None,ok=ok))
                if not ok:issues.append(dict(job=jobid,source=name))
                if ok:sources[str(p)]=dict(path=str(p),sha256=digest)
            for rp in rps:
                r=read(rp)
                if r.get('status')!='completed':continue
                ties={k:r.get(k)==j.get(k) for k in ('source_hash','dataset_sha256','protocol_sha256','protocol_hash','parent_recipe_hash') if k in j}
                if not all(ties.values()):issues.append(dict(job=jobid,result=str(rp),ties=ties))
                cp=r.get('curves_path')
                item=dict(job_id=jobid,fold=r.get('fold',r.get('split')),module=module,config=j.get('config'),
                          source_hash=j.get('source_hash'),job=binding(jp),result=binding(rp),
                          frozen_source_bindings=checks,job_result_ties=ties,status=r['status'],
                          metrics=r.get('metrics'),parent_metrics=r.get('parent_metrics'),
                          train_metrics=r.get('train_metrics'),selection_metrics=r.get('selection_metrics'),
                          delta=r.get('score_delta_vs_same_local_parent'),selected_settings=r.get('selected_settings'))
                if cp and Path(cp).exists():item.update(curves=binding(cp),curve_summary=curve_summary(cp))
                jobs.append(item)
    # Read only old completed robust-kernel snapshots/results; never weights or processes.
    other=[]
    for jp in sorted((STEEL1/'jobs').glob('*K_*.json')):
        j=read(jp);rp=Path(j['out'])/'RESULT.json'
        if not rp.exists():continue
        r=read(rp);snap=Path(j['snapshot']); checks=[]
        for key in ('sources','config','fold','stage','data_sha256'):
            if r.get(key)!=j.get(key):issues.append(dict(job=j['id'],result=str(rp),mismatch=key))
        for name in ('robust_kernel_model.py','legacy_kernel.py'):
            p=snap/name;expected=j['sources'][name];ok=sha(p)==expected
            checks.append(dict(path=str(p),expected=expected,actual=sha(p),ok=ok))
            if not ok:issues.append(dict(job=j['id'],source=name))
            sources[str(p)]=dict(path=str(p),sha256=sha(p))
        other.append(dict(job=binding(jp),result=binding(rp),config=j['config'],
                          frozen_source_bindings=checks,result_content=r))
    # Controlled source inventory excludes copied snapshots and third-party packages.
    inventory=[];pattern=re.compile(r'robust|quantile|student|laplace|\bLAD\b|huber|\bIRLS\b',re.I)
    for root in (OLD,EARLY):
        for p in sorted(root.glob('*.py')):
            lines=p.read_text('utf-8-sig').splitlines()
            hits=[dict(line=i+1,text=v[:300]) for i,v in enumerate(lines) if pattern.search(v)]
            if hits:inventory.append(dict(source=binding(p),hits=hits))
    result=dict(status='AUDIT_COMPLETE_NO_TRAINING',completed_steel2_records=len(jobs),
                completed_steel1_robust_records=len(other),binding_issues=issues,
                bound_frozen_sources=list(sources.values()),steel2_records=jobs,
                steel1_completed_robust=other,keyword_inventory=inventory,
                data_labels_read=False,model_weights_read=False,processes_touched=False,
                query_labels_used_for_fit=False,scientific_gain_claim=False)
    (OUT/'HISTORY_AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
    focus=[v for v in jobs if v['job_id'].startswith(('E255_','E256_','E266_','E267_','E268_','E269_','E271_'))]
    print(json.dumps(dict(records=len(jobs),steel1=len(other),issues=issues,
          focus=[{k:v[k] for k in ('job_id','fold','delta','train_metrics','selection_metrics','metrics')} for v in focus]),ensure_ascii=False))

if __name__=='__main__':main()
