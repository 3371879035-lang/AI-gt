"""Pure stdlib request/admission checks. Call BEFORE torch/CUDA probing.

No receipt written here is an approval. Missing actual gates fail closed.
Job bytes contain no admission ref. A separate Root certificate binds the exact
whole job file bytes, and both immutable refs are passed through CLI arguments.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

PROPOSAL_SHA = 'e48b231920df711ca32c8148542511da5f5f4d3c55e8178e425e3b02937c757b'
CORE_FILES = ('coefficient_model.py', 'candidate_engine.py', 'candidate_contract.py',
              'candidate_worker.py', 'saved_audit.py')
MODES = ('engineering_cpu_synthetic', 'engineering_cpu_FIT_zero',
         'engineering_cuda_FIT', 'scientific_fold', 'scientific_fullFIT')
ROLES = ('synthetic', 'fold', 'blind_confirmation', 'fullFIT')


def require(ok, message):
    if not ok: raise ValueError(message)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def verify_ref(ref):
    require(isinstance(ref, dict) and set(ref) == {'path', 'sha256'}, 'Exact file ref')
    require(isinstance(ref['path'], str) and Path(ref['path']).is_absolute(), 'Absolute ref path')
    require(isinstance(ref['sha256'], str) and len(ref['sha256']) == 64, 'SHA256 ref')
    require(file_sha(ref['path']) == ref['sha256'], 'Actual ref byte hash mismatch')
    return Path(ref['path'])


def read_ref(ref):
    return json.loads(verify_ref(ref).read_text(encoding='utf-8'))


def source_hashes(source_dir):
    root = Path(source_dir).resolve()
    return {name: file_sha(root/name) for name in CORE_FILES}


def validate_actor_ref(decision_ref,binding, *, selecting=False):
    d=read_ref(decision_ref)
    fields={'schema','study_sha256','proposal_sha256','source_hashes','scope_id',
        'observation_ref','observation_sha256','feedback_sha256','history_sha256',
        'actor_id','action','completed_step','next_step','selected_step','stop_kind','reason'}
    require(set(d)==fields and d['schema']=='model_budget_decision_v2','Exact independent actor decision schema')
    require(d['proposal_sha256']==PROPOSAL_SHA and d['source_hashes']==binding['source_hashes']
        and d['scope_id']=='repeat_f0_inner','Current actor source/proposal/reward scope')
    require(d['actor_id'] and d['reason'],'Actual independent actor identity/reason')
    o=read_ref(d['observation_ref'])
    require(o.get('schema')=='model_led_observation_v2' and o.get('simulation_only') is False,'Actual audited observation, never fixture')
    for k in ('study_sha256','proposal_sha256','source_hashes','scope_id','completed_step','feedback_sha256','history_sha256'):
        require(d[k]==o[k],'Actor consumed current observation '+k)
    require(d['observation_sha256']==d['observation_ref']['sha256'],'Actual observation byte hash')
    require(o['feedback_sha256']==o['feedback_ref']['sha256'] and o['history_sha256']==o['history_ref']['sha256'],'Observation feedback/history refs')
    feedback=read_ref(o['feedback_ref']);verify_ref(o['history_ref'])
    require(feedback.get('schema')=='coefficient_local_feedback_v1' and feedback.get('simulation_only') is False
        and feedback.get('scope_id')=='repeat_f0_inner' and feedback.get('step')==d['completed_step'],
        'Actual own-inner feedback at this completed point')
    require(set(o['terminal'])=={'P','C','J'},'All matched terminal arms')
    for arm,terminal in o['terminal'].items():
        verify_ref(terminal['checkpoint']);pr=terminal['proofs']
        require({'worker','FIT_audit','query_audit'}<=set(pr),'All actual terminal saved proofs')
        w=read_ref(pr['worker'])
        require(w.get('schema')=='coefficient_candidate_worker_receipt_v1' and w.get('status')=='completed'
            and w.get('engineering_only') is False and w.get('simulation_only') is False,'Actual science terminal worker')
        require(w['scope_id']=='repeat_f0_inner' and w['arm']==arm and w['completed_step']==d['completed_step']
            and w['global_updates']==d['completed_step'],'Complete matched arm clocks')
        require(w['proposal']['sha256']==PROPOSAL_SHA and w['source_hashes']==binding['source_hashes'],'Terminal actual sources')
        require(w['query_features_physically_absent'] is True and w['query_truth_physically_absent'] is True,'Training query isolation')
        require('saved_FIT_audits' in pr and isinstance(pr['saved_FIT_audits'],list),
                'Every saved FIT point audit, including segment start')
        expected={p['step']:p['checkpoint'] for p in w['checkpoint_records']}
        require(len(expected)==len(w['checkpoint_records']) and len(pr['saved_FIT_audits'])==len(expected),
                'Saved FIT audit count exactly covers unique checkpoint records')
        require(d['completed_step'] in expected and terminal['checkpoint']=={
            k:expected[d['completed_step']][k] for k in ('path','sha256')},'Actual worker terminal checkpoint bytes')
        audited=set()
        for audit_ref in pr['saved_FIT_audits']:
            saved=read_ref(audit_ref);st=saved.get('step')
            require(st in expected and st not in audited and saved['checkpoint_ref']=={
                k:expected[st][k] for k in ('path','sha256')},'Every actual saved checkpoint byte hash')
            require(saved.get('schema')=='coefficient_saved_state_audit_v1' and saved.get('passed') is True
                and saved['scope_id']=='repeat_f0_inner' and saved['arm']==arm and saved['audit_role']=='FIT',
                'Saved point exact role/scope/arm')
            require(saved['proposal']['sha256']==PROPOSAL_SHA and saved['source_hashes']==binding['source_hashes']
                and saved['complete_state_digest']==expected[st]['complete_state_sha256'],
                'All saved points current source/complete-state binding')
            require(saved['optimizer_and_allRNG_inspection'] is True and saved['state_before_after_same'] is True
                and saved['new_updates']==0 and saved['query_truth_loads']==0,'Every saved point immutable zero-update audit')
            verify_ref(saved['checkpoint_ref']);audited.add(st)
        require(audited==set(expected),'No missing saved point')
        for role in ('FIT','query'):
            a=read_ref(pr[role+'_audit'])
            require(a.get('schema')=='coefficient_saved_state_audit_v1' and a.get('passed') is True,'Actual passed terminal saved audit')
            require(a['scope_id']=='repeat_f0_inner' and a['arm']==arm and a['step']==d['completed_step']
                and a['audit_role']==role and a['checkpoint_ref']==terminal['checkpoint'],'Audit exact arm/checkpoint/role')
            require(a['proposal']['sha256']==PROPOSAL_SHA and a['source_hashes']==binding['source_hashes'],'Audit sources')
            require(a['complete_state_digest']==terminal['complete_state_sha256']==w['terminal_complete_state_sha256']
                and a['optimizer_and_allRNG_inspection'] is True and a['state_before_after_same'] is True
                and a['new_updates']==0 and a['query_truth_loads']==0,'Complete savedstate/zero audit updates')
    if selecting:
        require(d['action']=='freeze_observed_C_checkpoint' and d['selected_step']==d['completed_step']
            and d['next_step'] is None and d['stop_kind'] is None and o['eligible_C'] is True,'Only eligible actually observed C selection')
    else:
        require(d['action']=='continue_matched' and d['completed_step']==binding['from_step']
            and d['next_step']==binding['to_step'] and d['selected_step'] is None and d['stop_kind'] is None,'Exact actor-selected next segment')
        require(binding['resume_checkpoint']==o['terminal'][binding['arm']]['checkpoint'],'Resume exact actual saved terminal of this arm')
    return d,o


def validate_selection_ref(selection_ref,binding):
    s=read_ref(selection_ref)
    fields={'schema','study_sha256','proposal_sha256','source_hashes','selected_arm',
        'selected_step','decision_ref','observation_ref','origin_scope_id',
        'cold_confirmation_required','fullFIT_requires_separate_admission'}
    require(set(s)==fields and s['schema']=='coefficient_selection_freeze_v1','Exact selection freeze schema')
    require(s['proposal_sha256']==PROPOSAL_SHA and s['source_hashes']==binding['source_hashes']
        and s['selected_arm']=='C' and s['selected_step']==binding['to_step'],'Frozen C source/recipe/observed epoch')
    require(s['origin_scope_id']=='repeat_f0_inner' and s['cold_confirmation_required'] is True
        and s['fullFIT_requires_separate_admission'] is True,'Cold confirmation/fullFIT roles')
    require(binding['from_step']==0 and binding.get('resume_checkpoint') is None,'No fold parent in cold confirmation/fullFIT')
    d,o=validate_actor_ref(s['decision_ref'],binding,selecting=True)
    require(d['study_sha256']==s['study_sha256'] and s['observation_ref']==d['observation_ref']
        and s['selected_step']==d['selected_step'],'Selection actual consumed actor observation')
    return s


def validate_binding(binding, source_dir, admission_ref=None, request_ref=None):
    required = {'schema', 'mode', 'scope_kind', 'scope_id', 'arm', 'from_step',
                'to_step', 'seed', 'proposal', 'source_hashes', 'FIT_features',
                'FIT_targets', 'ordered_FIT_ids'}
    optional = {'resume_checkpoint', 'actor_decision', 'selection_freeze'}
    require(isinstance(binding, dict) and required <= set(binding)
            and set(binding) <= required | optional, 'Exact closed job schema')
    require(binding['schema'] == 'coefficient_candidate_job_v2', 'Job schema')
    require(binding['mode'] in MODES and binding['scope_kind'] in ROLES, 'Mode/scope kind')
    require(binding['arm'] in ('P', 'C', 'J'), 'Fixed arm')
    require(isinstance(binding['scope_id'], str) and binding['scope_id'], 'Scope identity')
    require(type(binding['seed']) is int and 0 <= binding['seed'] < 2**32, 'Fixed seed')
    start, end = binding['from_step'], binding['to_step']
    require(type(start) is int and type(end) is int and 0 <= start <= end <= 6000,
            'Global bounded update clock')
    verify_ref(binding['proposal'])
    require(binding['proposal']['sha256'] == PROPOSAL_SHA, 'Current exact proposal')
    require(binding['source_hashes'] == source_hashes(source_dir), 'Exact current core sources')
    synthetic = binding['mode'] == 'engineering_cpu_synthetic'
    if synthetic:
        require(binding['scope_kind'] == 'synthetic' and end <= 3,
                'CPU synthetic <=3 engineering main updates')
        require(all(binding[k] is None for k in ('FIT_features', 'FIT_targets',
                'ordered_FIT_ids')) and admission_ref is None and request_ref is None,
                'Synthetic test no private refs/admission')
        return dict(engineering_only=True, scientific=False, admitted_end=end,
                    request_sha256=None)
    require(read_ref(request_ref) == binding, 'Binding equals actual whole request file')
    require(binding['scope_kind'] != 'synthetic', 'Actual FIT scope')
    for key in ('FIT_features', 'FIT_targets', 'ordered_FIT_ids'): verify_ref(binding[key])
    if start: verify_ref(binding.get('resume_checkpoint'))
    else: require(binding.get('resume_checkpoint') is None, 'Cold origin cannot import parent')
    scientific = binding['mode'].startswith('scientific_')
    if binding['mode'] == 'engineering_cpu_FIT_zero': require(start == end == 0, 'Actual CPU FIT zero-update only')
    if binding['mode'] == 'engineering_cuda_FIT': require(end <= 3, 'Actual GPU engineering main cap3; Root aggregate cap separately')
    if scientific:
        require(start in (0, 500, 2000) and end in (500, 2000, 6000) and start < end,
                'Frozen scientific segment endpoints')
        if binding['scope_id'] == 'repeat_f0_inner' and start == 0:
            require(end == 500, 'f0 first segment500, not auto6000')
        if start:
            require((start, end) in ((500, 2000), (2000, 6000)), 'Matched next segment only')
            verify_ref(binding.get('actor_decision'))
            validate_actor_ref(binding['actor_decision'],binding)
        if binding['scope_id'] != 'repeat_f0_inner': validate_selection_ref(binding.get('selection_freeze'),binding)
        require((binding['mode'] == 'scientific_fullFIT') == (binding['scope_kind'] == 'fullFIT'),
                'FullFIT port explicit; no fold checkpoint deployment')
        if binding['scope_kind'] == 'fullFIT': require(start == 0 and binding['arm']=='C', 'Cold selected C fullFIT origin')
    admission = read_ref(admission_ref)
    require(admission.get('schema') == 'coefficient_root_admission_v1'
            and admission.get('passed') is True and admission.get('approved_by') == 'root',
            'Actual Root admission required')
    require(admission.get('kind') == ('scientific' if scientific else 'engineering'), 'Admission kind')
    require(admission.get('request_sha256') == request_ref['sha256']
            and admission.get('request_path') == request_ref['path'],
            'Exact whole published job binding, no self-reference')
    require(admission.get('proposal_sha256') == PROPOSAL_SHA
            and admission.get('source_hashes') == binding['source_hashes'], 'Root proposal/core binding')
    for key in ('scope_id', 'scope_kind', 'from_step', 'to_step'):
        require(admission.get(key) == binding[key], 'Root exact scope/clock '+key)
    require(binding['arm'] in admission.get('arms', []), 'Root admitted arm')
    require(admission.get('science_updates') == (end-start if scientific else 0)
            and admission.get('engineering_updates') == (0 if scientific else end-start),
            'Independent engineering/science budgets')
    if scientific:
        expected = {'CPU': 'coefficient_CPU_engineering_gate_v1',
                    'CUDA': 'coefficient_CUDA_engineering_gate_v1',
                    'freeze': 'coefficient_scientific_freeze_v1'}
        require(set(admission.get('gate_refs', {})) == set(expected), 'All actual scientific gates')
        for role, schema in expected.items():
            gate = read_ref(admission['gate_refs'][role])
            require(gate.get('schema') == schema and gate.get('passed') is True
                    and gate.get('proposal_sha256') == PROPOSAL_SHA
                    and gate.get('source_hashes') == binding['source_hashes'], 'Actual source-bound gate '+role)
        require(admission.get('actor_decision_ref') == binding.get('actor_decision'),
                'Root binds exact actual actor decision')
    return dict(engineering_only=not scientific, scientific=scientific,
                admitted_end=end, request_sha256=request_ref['sha256'])


def validate_audit_binding(binding, source_dir, admission_ref, request_ref):
    fields={'schema','proposal','source_hashes','scope_id','scope_kind','arm','step',
            'checkpoint','features','ordered_ids','targets','audit_role'}
    require(isinstance(binding,dict) and set(binding)==fields,'Closed saved-audit schema')
    require(binding['schema']=='coefficient_saved_audit_request_v1','Saved audit request')
    require(binding['audit_role'] in ('FIT','query'),'Audit role')
    require(binding['arm'] in ('P','C','J') and binding['scope_kind'] in ROLES,'Audit model role')
    require(type(binding['step']) is int and 0<=binding['step']<=6000,'Saved audit clock')
    require(read_ref(request_ref)==binding,'Audit exact whole request bytes')
    verify_ref(binding['proposal']);require(binding['proposal']['sha256']==PROPOSAL_SHA,'Audit current proposal')
    require(binding['source_hashes']==source_hashes(source_dir),'All decoder/worker source hashes')
    for k in ('checkpoint','features','ordered_ids'):verify_ref(binding[k])
    if binding['audit_role']=='query':
        require(binding['targets'] is None,'Query target physically absent')
        require(binding['step'] in (500,2000,6000) and binding['scope_kind']!='synthetic',
                'Only prospectively allowed scientific query endpoints')
    else:verify_ref(binding['targets'])
    a=read_ref(admission_ref)
    require(a.get('schema')=='coefficient_root_admission_v1' and a.get('passed') is True
            and a.get('approved_by')=='root' and a.get('kind')=='saved_audit','Actual audit admission')
    require(a.get('request_sha256')==request_ref['sha256'] and a.get('request_path')==request_ref['path'],'Audit request exact actual bytes')
    require(a.get('proposal_sha256')==PROPOSAL_SHA and a.get('source_hashes')==binding['source_hashes'],'Audit all source/proposal binding')
    require(a.get('scope_id')==binding['scope_id'] and a.get('scope_kind')==binding['scope_kind']
            and binding['arm'] in a.get('arms',[]) and a.get('step')==binding['step'],'Audit exact source role/step')
    require(a.get('science_updates')==0 and a.get('engineering_updates')==0,'Saved audit zero updates')
    if binding['audit_role']=='query':require(a.get('admitted_query_step')==binding['step'],'Only prospectively allowed query point')
    return a
