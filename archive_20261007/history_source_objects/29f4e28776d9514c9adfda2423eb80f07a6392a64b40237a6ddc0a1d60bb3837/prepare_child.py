from pathlib import Path
import json,hashlib
H=Path(__file__).parent;P=H.parent/'recursion_boundary'
s=(P/'gmdh_model.py').read_text();old='        pool=[q[1] for q in retained]';new="        pool=sorted(set([f'x{i}' for i in range(f.shape[1])]+[q[1] for q in retained]))"
assert s.count(old)==1;(H/'gmdh_model.py').write_text(s.replace(old,new))
t=(P/'test_contracts.py').read_text().replace("HERE.parent/'gmdh_model.py'","HERE.parent/'gmdh_model.py'")
insert="""
def raw_reentry():
    z=np.random.default_rng(7).uniform(-1,1,(700,26));tt=40+z.sum(1);nn=[f'f{i}' for i in range(26)]
    m=construct(z,tt,nn,'composed');first=m.state['diagnostics']['layers'][0]
    first_kept={q['id']:q for q in first['candidate_bindings'] if q['id'] in first['retained']}
    ancestry={p for q in first_kept.values() for p in q['parents']}
    missing={f'x{i}' for i in range(26)}-ancestry
    assert missing and len(m.state['diagnostics']['layers'])>=2
    later=[n for n in m.state['nodes'] if not n['id'].startswith('L1_') and any(p in missing for p in n['parents'])]
    assert later, 'No retained later node restored initially omitted raw access'
    assert any(np.linalg.norm(q['coef'][1:])>1e-5 for q in later)
    counts=[q['candidates'] for q in m.state['diagnostics']['layers']]
    assert counts[0]==325 and counts[1]==561
    tests.append(dict(name='raw_reentry_observation',status='PASS',missing_raw_ids=sorted(missing),later_retained_restored=[q['id'] for q in later],candidate_counts=counts,chosen=m.state['chosen']))
check('later_retained_nodes_restore_omitted_raw_access',raw_reentry)
"""
t=t.replace("report=dict(status='PASS'",insert+"\nreport=dict(status='PASS'")
(H/'test_contracts.py').write_text(t)
(H/'PARENT_BINDINGS.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [P/'gmdh_model.py',P/'test_contracts.py',P/'TEST_REPORT.json',H.parent/'gmdh_model.py']},indent=2))
