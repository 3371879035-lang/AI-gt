"""Read only frozen source allowlists; writes a compact publication review."""
import ast, hashlib, json, re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

checks=[]
for folder in (ROOT/'representation_recovery_v1',ROOT/'baseline_recovery/composed_risk_v1'):
    session=read(folder/'SESSION.json')
    for relative,expected in session['sources'].items():
        path=Path(session['snapshot'])/relative
        assert sha(path)==expected, str(path)
        text=path.read_text(encoding='utf-8-sig')
        excluded=relative in {'canonical_source/source/baseline_lineage.json','canonical_source/source/expert_training_decisions.json'}
        findings=[]
        if path.suffix=='.py':
            tree=ast.parse(text)
            # Long literal numerical vectors are not normal source recipes.
            for node in ast.walk(tree):
                if isinstance(node,(ast.List,ast.Tuple)) and len(node.elts)>=24 and all(isinstance(v,ast.Constant) and isinstance(v.value,(int,float)) for v in node.elts):
                    findings.append('embedded_long_numeric_literal_line_'+str(node.lineno))
                if isinstance(node,ast.Constant) and isinstance(node.value,str) and re.search(r'(?:-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{24,}|sk-[A-Za-z0-9]{24,})',node.value):
                    findings.append('credential_pattern_line_'+str(node.lineno))
        else:
            payload=json.loads(text)
            def inspect(v,where='root'):
                if isinstance(v,dict):
                    for k,w in v.items():
                        if k.lower() in ('password','api_key','private_key','access_token') and w:findings.append('credential_key_'+where+'.'+k)
                        inspect(w,where+'.'+k)
                elif isinstance(v,list):
                    if len(v)>=24 and all(isinstance(w,(int,float)) for w in v):findings.append('long_numeric_json_'+where)
                    for w in v:inspect(w,where)
            inspect(payload)
        checks.append(dict(scope=folder.name,source=relative,sha256=expected,bytes=path.stat().st_size,
            publication='HASH_ONLY_EXCLUDED' if excluded else 'SOURCE_ALLOWLIST_PASS',findings=findings))
assert not any(c['findings'] for c in checks)
record=dict(status='PASS_WITH_TWO_METADATA_HASH_ONLY_EXCLUSIONS',read_only=True,source_mutated=False,files_checked=len(checks),
    source_files_approved=sum(c['publication']=='SOURCE_ALLOWLIST_PASS' for c in checks),checks=checks,
    forbid_publication=['SESSION protocol split arrays','STATE full job/data packets','blind_data','metric_only','checkpoints and trained weights','prediction files','CSV/ZIP','row losses','full AUDIT_REVIEW'],
    provenance='Own authored adaptation plus restored local canonical source. Preserve source hashes and local Git provenance. No upstream author source copied into recovery implementation; conceptual method citations do not confer an upstream implementation license.',
    license='This review does not add or change a repository license. Existing local-source license and upstream attribution requirements remain applicable.')
out=ROOT/'publication/SOURCE_PRIVACY_REVIEW_0325.json'
out.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:record[k] for k in ('status','read_only','source_mutated','files_checked','source_files_approved')}))
