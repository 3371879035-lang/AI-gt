"""Offline evidence-gated release state machine. Never trains or submits.

Root/runner supplies hash-bound receipts. Source readiness is not execution.
Each fixed fold must beat its same-fold parent AND exact control. A second
reused fold is replication evidence, not pristine holdout or official gain.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse, copy, csv, hashlib, io, json, math, os, uuid, zipfile

R=Path(__file__).resolve().parents[1]
LEGACY_R=Path(r'D:\AI+钢铁2\research\20261003_causal_reset')
STAGES=('SOURCE_READY','REVIEWED','ADMITTED','FIT_COMPLETE','TRANSFER_QUALIFIED','PACKAGE_VERIFIED')
COUNTS=('fits','supervised_updates','weight_updates','training_vjps','extra_vjps')
TZ=timezone(timedelta(hours=8),'Asia/Shanghai')
class Rejected(ValueError):pass
class BudgetExhausted(Rejected):pass

def require(value,reason):
    if not value:raise Rejected(reason)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def utc_now():return datetime.now(timezone.utc)
def timestamp(value):
    d=datetime.fromisoformat(value)
    require(d.tzinfo is not None,'Timezone-aware timestamp required')
    return d.astimezone(timezone.utc)
def json_read(path):
    def invalid(v):raise Rejected('Nonfinite JSON token '+v)
    return json.loads(Path(path).read_text('utf-8-sig'),parse_constant=invalid)
def store(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,path)
def genuine_integer(value):return type(value) is int and value>=0
def finite_number(value):return type(value) in (int,float) and math.isfinite(value)
def pointer(value,path):
    for key in path:
        value=value[key] if type(value) is dict else value[int(key)]
    return value

class Pipeline:
    def __init__(self,home=None,root=R,clock=utc_now):
        self.root=Path(root).resolve();self.home=Path(home or self.root/'release_pipeline').resolve();self.clock=clock
        require(self.home.is_relative_to(self.root),'Pipeline writes must remain under research root')
        self.home.mkdir(parents=True,exist_ok=True)
    def now(self):
        d=self.clock();require(d.tzinfo is not None,'Clock timezone required');return d.astimezone(timezone.utc)
    def path(self,relative):
        require(type(relative) is str and not Path(relative).is_absolute(),'Research-relative artifact path required')
        p=(self.root/relative).resolve();require(p.is_relative_to(self.root),'Artifact escaped research root');return p
    def ref(self,item):
        require(type(item) is dict and set(item)=={'path','sha256'},'Exact artifact path/hash ref required')
        p=self.path(item['path']);require(p.is_file(),'Artifact missing: '+item['path'])
        require(type(item['sha256']) is str and len(item['sha256'])==64 and sha(p)==item['sha256'],'Artifact hash drift: '+item['path'])
        return p
    def read(self,item):return json_read(self.ref(item))
    def bindings(self,items):
        require(type(items) is dict and bool(items),'Nonempty source/input bindings required')
        for path,digest in items.items():self.ref(dict(path=path,sha256=digest))
    def resources(self,c,logical=None):
        settings_path=self.root/'SETTINGS.json';settings=json_read(settings_path);profile=c['resource_contract']
        fixed=dict(native_threads=1,interop_threads=1,preimport_gib=5.9,runtime_reserve_gib=5.,unknown_worker_gib=1.4)
        require(set(profile)==set(fixed)|{'total_core_cap'} and all(profile[k]==v for k,v in fixed.items()),'Declared native/RAM resource profile required')
        require(settings['native_threads_per_worker']==1 and settings['preimport_min_gib']==5.9 and settings['runtime_reserve_gib']==5. and settings['default_unknown_worker_gib']==1.4,'Current real root resource authorization differs')
        logical=os.cpu_count() if logical is None else logical
        require(genuine_integer(profile['total_core_cap']) and 1<=profile['total_core_cap']<=settings['total_cpu_cap']<=logical,'Core cap must be authorized by real root settings and not exceed logical cores')
        return dict(path='SETTINGS.json',sha256=sha(settings_path),observed_root_cap=settings['total_cpu_cap'],frozen_experiment_cap=profile['total_core_cap'])
    def ids(self,ref,allow_empty=False):
        value=self.read(ref)
        require(type(value) is list and (allow_empty or value) and len(value)==len(set(value)) and all(type(v) is str for v in value),'Distinct identity rows required; empty only for explicit unfitted ancestors')
        return set(value)
    def training_function_contract(self,c):
        training=c['training_source_graph'];query=c['deployed_source_graph']
        if training.get('schema')!='training_graph_with_declared_fit_anchors_v1':
            require(training==query,'Training and submission source graphs must be identical before fit')
            return None
        require(set(training)=={'schema','query_function_graph','fit_anchor_by_arm'} and training['query_function_graph']==query==c['exact_control_source_graph'],'Declared anchor pair must share the exact learnable/query function, member roles and calibration recipe')
        anchors=training['fit_anchor_by_arm'];require(set(anchors)=={'control','child'},'Both actual FIT anchors must be explicitly declared before fitting')
        for arm,kind in [('control','row_excluded_oof'),('child','supervised_self_fit_anchor')]:
            anchor=anchors[arm]
            require(set(anchor)=={'use_kind','source_ref','recipe_ref','calibration_recipe_ref'} and anchor['use_kind']==kind,'Predeclared OOF/fullFIT training anchor mismatch; cannot silently claim identical training functions')
            for key in ('source_ref','recipe_ref','calibration_recipe_ref'):self.ref(anchor[key])
        require(anchors['control']!=anchors['child'] and query['uses_teacher_or_meta'] is True,'The anchor switch must declare its real difference and teacher ancestry')
        return anchors
    def teacher_audit(self,c,ref,rows,eval_rows):
        if type(ref) is dict and set(ref)=={'ref','pointer'}:
            require(type(ref['pointer']) is list,'Actual embedded audit pointer required')
            audit=pointer(self.read(ref['ref']),ref['pointer'])
        else:audit=self.read(ref)
        require(type(audit) is dict,'Actual bound teacher audit object required')
        fit=self.ids(audit['fit_rows']);predicted=self.ids(audit['prediction_rows']);kind=audit['use_kind']
        require(kind in ('row_excluded_oof','supervised_self_fit_anchor'),'Explicit audited teacher use kind required')
        expected_data=c['data_ref']['sha256'];expected_units=c['units'];context=c.get('teacher_audit_context')
        if context is not None:
            require(set(context)=={'units','data_identity_ref','data_identity_pointer'} and context['units'] in (c['units'],dict(Iron='ton',Time='minute')),'Explicit TON/MIN-equivalent native audit context required')
            context_ref=context['data_identity_ref'];require(c['input_bindings'].get(context_ref['path'])==context_ref['sha256'],'Scientific dataset fingerprint context must be an actual input-hash-bound artifact')
            expected_data=pointer(self.read(context_ref),context['data_identity_pointer']);expected_units=context['units']
            require(type(expected_data) is str and len(expected_data)==64,'Actual source dataset identity field required; cannot invent a dataset hash')
        require(audit['data_sha256']==expected_data and audit['units']==expected_units,'Teacher/meta data/units drift')
        require(fit<=rows and not fit&eval_rows,'Teacher/meta fit touches current inner/outer evaluation or exceeds current FIT')
        require(audit['global_oof_resplit'] is False and audit['fit_scope']=='current_nested_fold','Global OOF teacher/composer re-split forbidden')
        if kind=='row_excluded_oof':require(not fit&predicted and predicted<=rows,'Row-excluded OOF teacher must exclude its own FIT prediction rows')
        else:
            require(predicted<=rows and not predicted&eval_rows and audit.get('self_label_paths_declared') is True and audit.get('usage_domain')=='supervised_fit_loss_anchor' and audit.get('honest_oof_risk') is False,'Supervised self-FIT forward is permitted only for explicitly declared FIT loss anchors, never OOF/evaluation features')
        if 'ancestor_trace_ref' in audit:
            trace=pointer(self.read(audit['ancestor_trace_ref']),audit['ancestor_trace_pointer']);seen=[]
            def inspect(value):
                if type(value) is dict:
                    for key,child in value.items():
                        if key in ('fit_idx','calibration_fit_idx','inner_train_global_idx','inner_stop_global_idx'):
                            require(type(child) is list and len(child)==len(set(child)) and all(type(v) is str or type(v) is int and v>=0 for v in child),'Actual ancestry row identity encoding required')
                            ancestor_rows={str(v) for v in child};seen.append(key)
                            require(ancestor_rows<=fit and not ancestor_rows&eval_rows,'Hash-bound teacher/preprocessing/selection/calibration trace escapes its actual FIT or uses evaluation rows')
                            if kind=='row_excluded_oof':require(not ancestor_rows&predicted,'OOF ancestor includes its own prediction row')
                        inspect(child)
                elif type(value) is list:
                    for child in value:inspect(child)
            inspect(trace)
            require(type(trace) is dict and 'fit_idx' in trace and {str(v) for v in trace['fit_idx']}==fit and seen,'Actual bound teacher trace must identify this audited teacher FIT, not boolean ancestry claims')
        else:
            ancestors=audit['ancestor_fit_audits']
            require(type(ancestors) is list and ancestors and {v['role'] for v in ancestors}>={'teacher','preprocessing','internal_selection','calibration'},'Complete bound teacher/preprocessing/selection/calibration ancestry required')
            for ancestor in ancestors:
                for field in ('source_ref','recipe_ref'):self.ref(ancestor[field])
                require(type(ancestor['fitted']) is bool,'Explicit fitted/no-op ancestor declaration required')
                ancestor_rows=self.ids(ancestor['fit_rows'],allow_empty=not ancestor['fitted'])
                require(bool(ancestor_rows)==ancestor['fitted'] and ancestor_rows<=fit and not ancestor_rows&eval_rows,'Every ancestor must remain inside its actual teacher FIT and exclude all inner/outer evaluation')
                if kind=='row_excluded_oof':require(not ancestor_rows&predicted,'OOF calibration/preprocessing/selection ancestor includes an OOF prediction row')
        return audit
    def support(self,c,fold):
        value=self.read(c['fold_support_refs'][fold]);all_ids=self.ids(c['training_rows_ref'])
        require(value['fold']==fold and value['data_sha256']==c['data_ref']['sha256'] and value['training_rows_sha256']==c['training_rows_ref']['sha256'] and value['units']==c['units'],'Fold/data/row/TON-MIN identity drift')
        a=self.ids(value['inner_fit_rows']);b=self.ids(value['inner_eval_rows']);tr=self.ids(value['ownrefit_rows']);va=self.ids(value['outer_eval_rows'])
        require(not a&b and a|b==tr and not tr&va and tr|va<=all_ids,'Nested fold rows overlap/outside frozen training universe')
        return value,dict(selection=(a,b|va),refit=(tr,va))
    def graph(self,c,ref,rows,eval_rows,role):
        value=self.read(ref);expected=c['exact_control_source_graph'] if role=='control' else c['deployed_source_graph']
        require(value['schema']=='training_serving_graph_v1' and value['source_graph']==expected,'Training/deployed graph or member集合 differs')
        require(value['data_sha256']==c['data_ref']['sha256'] and value['units']==c['units'] and value['parent_recipe_sha256']==c['parent_recipe_ref']['sha256'],'Graph data/units/same parent identity drift')
        uses_combiner=expected['uses_combiner'];require(type(uses_combiner) is bool,'Explicit combiner graph declaration required')
        require(self.ids(value['training_rows'])==rows and value['global_oof_resplit'] is False and value['combiner_oof_scope']==('nested_current_fold' if uses_combiner else 'not_used'),'Global OOF re-split or wrong current combiner training scope/rows')
        members=value['members'];specs={m['member_id']:m for m in expected['members']}
        require(len(members)==len(specs) and {m['member_id'] for m in members}==set(specs),'Exact source-graph member集合 required')
        for member in members:
            spec=specs[member['member_id']]
            require(member['source_ref']==spec['source_ref'] and member['recipe_ref']==spec['recipe_ref'] and member['calibration_recipe_ref']==spec['calibration_recipe_ref'],'Member source/recipe/calibration recipe drift')
            for key in ('source_ref','recipe_ref','calibration_recipe_ref','model_ref','calibration_parameters_ref'):self.ref(member[key])
            require(self.ids(member['training_rows'])==rows and member['units']==c['units'],'Member fit row/units identity drift')
        audits=value['teacher_fit_audits'];uses_teacher=expected['uses_teacher_or_meta']
        require(type(uses_teacher) is bool and value['uses_teacher_or_meta']==uses_teacher and type(audits) is list,'Explicit teacher/meta graph declaration required')
        require(bool(audits) if uses_teacher else audits==[],'Teacher/meta graphs need actual boundary audits; raw graphs must declare no teacher/meta use')
        inspected=[self.teacher_audit(c,ref,rows,eval_rows) for ref in audits]
        anchors=self.training_function_contract(c)
        if anchors is not None:
            require(value['training_anchor_declaration']==anchors[role] and value['serving_reads_training_anchor'] is False,'Actual training anchor provenance must match the predeclared arm; query must not consume FIT anchor/cache')
            require(any(a['use_kind']==anchors[role]['use_kind'] for a in inspected),'Actual FIT anchor lacks a corresponding complete use-kind/ancestor audit')
        return value
    def config_path(self,experiment):
        require(type(experiment) is str and experiment and all(c.isalnum() or c in '_-' for c in experiment),'Safe experiment ID required')
        return self.home/'runs'/experiment/'CONFIG.json'
    def state_path(self,experiment):return self.config_path(experiment).with_name('STATE.json')
    def registry(self):
        p=self.home/'REGISTRY.json';return json_read(p) if p.exists() else dict(schema='release_registry_v1',recipes={},stopped_structures={})
    def lock(self):
        p=self.home/'MUTATION_LOCK';fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        os.write(fd,str(os.getpid()).encode());os.close(fd);return p
    def configuration(self,experiment):
        c=json_read(self.config_path(experiment));s=json_read(self.state_path(experiment))
        require(canonical(c)==s['configuration_sha256'],'Frozen configuration drift; no seed/lr rescue')
        self.bindings(c['source_bindings']);self.bindings(c['input_bindings'])
        return c,s
    def event(self,state,kind,**payload):
        event=dict(sequence=len(state['events']),utc=self.now().isoformat(),kind=kind,**payload)
        event['previous_event_sha256']=canonical(state['events'][-1]) if state['events'] else None
        state['events'].append(event);return event
    def hold(self,c,s,reason,evidence=None):
        """Engineering failure is not evidence against a scientific mechanism."""
        s['held']=True;s['hold_reason']=reason;s['candidate_created']=False
        s.setdefault('first_hold_utc',self.now().isoformat())
        self.event(s,'ENGINEERING_HOLD_NO_AUTOMATIC_FIT_RETRY',reason=reason,evidence=evidence)
        store(self.state_path(c['experiment_id']),s)
    def stop(self,c,s,reason,evidence=None):
        s['stopped']=True;s['stop_reason']=reason;s['candidate_created']=False
        self.event(s,'REJECTED_STOP_FROZEN_RECIPE',reason=reason,evidence=evidence)
        registry=self.registry();registry['stopped_structures'][s['structural_recipe_sha256']]=dict(experiment_id=c['experiment_id'],recipe_sha256=s['recipe_sha256'],effective_scientific_identity=c['scientific_identity'],reason=reason,utc=self.now().isoformat(),scope='EXACT_EFFECTIVE_SCIENTIFIC_RECIPE_EXCLUDING_SEED_LR_ALIAS')
        store(self.home/'REGISTRY.json',registry);store(self.state_path(c['experiment_id']),s)
    def initialize(self,c):
        lock=self.lock()
        try:
            experiment=c['experiment_id'];path=self.config_path(experiment)
            require(not path.exists(),'Existing experiment: no duplicate initialization or fit retry')
            require(c['schema']=='release_configuration_v1' and c['dataset_version']=='synthetic_round2_v2','Fixed V2 configuration schema')
            require(c['timezone']=='Asia/Shanghai','Deadline timezone must be explicit Asia/Shanghai')
            deadline=None
            if c['deadline_asia_shanghai'] is not None:
                deadline=datetime.fromisoformat(c['deadline_asia_shanghai'])
                require(deadline.tzinfo is not None and deadline.utcoffset()==timedelta(hours=8),'Explicit +08:00 user deadline required')
                require(deadline>self.now(),'Deadline already passed')
                require(c['deadline_authority']=='explicit_user_deadline','Cannot invent or roll a user deadline')
            else:require(c['deadline_authority']=='notimedwindow','Exploration without explicit user deadline must say notimedwindow')
            require(type(c['folds']) is list and len(c['folds'])==2 and len(set(c['folds']))==2,'Exactly two distinct fixed reused folds required')
            require(c['fold_evidence_kind']=='reused_development_not_pristine','Do not relabel reused folds pristine')
            require(c['automatic_fit_retry'] is False and c['official_feedback_used_for_fit'] is False,'No fit retry or official-number optimization')
            require(c['units']==dict(tap_iron='TON',tap_time_len='MIN'),'Exact target units TON/MIN required')
            self.ref(c['data_ref']);require(c['data_ref']['sha256'] in c['input_bindings'].values(),'Dataset must be actually input-hash-bound')
            require(len(self.ids(c['training_rows_ref']))==2754,'Exact2754 non-label training row identities required')
            self.training_function_contract(c)
            for graph in (c['deployed_source_graph'],c['exact_control_source_graph']):
                require(type(graph['members']) is list and graph['members'] and len({m['member_id'] for m in graph['members']})==len(graph['members']),'Frozen distinct model sourcegraph members required')
                for member in graph['members']:
                    for field in ('source_ref','recipe_ref','calibration_recipe_ref'):self.ref(member[field])
            for field in ('parent_recipe_ref','control_recipe_ref','calibration_recipe_ref'):self.ref(c[field])
            require(c['parent_recipe_sha256']==c['parent_recipe_ref']['sha256'] and c['control_recipe_sha256']==c['control_recipe_ref']['sha256'],'Parent/control recipe must be actual hash-bound artifacts')
            for fold in c['folds']:self.support(c,fold)
            require(type(c['recipe']) is dict and bool(c['recipe']['structure']) and c['recipe']['mechanism_id'],'Explicit fixed scientific mechanism required')
            scientific=c['scientific_identity']
            require(type(scientific) is dict and set(scientific)=={'effective_structure','representation','supervision','starting_point'} and all(scientific.values()),'Exact effective scientific structure/representation/supervision/starting point required')
            require(scientific['effective_structure']==c['recipe']['structure'],'Scientific identity must include the effective recipe structure, not a family/name alias')
            require(genuine_integer(c['recipe']['seed']) and finite_number(c['minimum_gain']) and c['minimum_gain']>=0,'Frozen seed and nonnegative dual comparator margin required')
            require(type(c['counter_fields']) is dict and set(c['counter_fields'])=={'supervised_updates','weight_updates','primary_vjps','weight_vjps','extra_vjps'},'Declared source counter interface required')
            extra=c.get('additional_counter_fields',{})
            require(type(extra) is dict and not set(extra)&set(COUNTS) and all(type(k) is str and type(v) is str and v for k,v in extra.items()),'Explicit additional genuine source counter fields required')
            require(set(c['maximum_total_counts'])==set(COUNTS)|set(extra) and all(genuine_integer(v) for v in c['maximum_total_counts'].values()),'Finite full pipeline actual source-work caps required')
            calls=c['expected_fixed_calls']
            require(type(calls) is list and calls and len({(v['arm'],v['stage']) for v in calls})==len(calls),'Declare every actual fixed state call once')
            for call in calls:
                require(call['arm'] in ('control','child') and call['stage'] in ('selection','refit') and genuine_integer(call['actual_fit_calls']) and call['actual_fit_calls']<=1,'Explicit genuine per-state fit call count required')
                require(c['state_names_by_arm'][call['arm']][call['stage']],'Every actual call must declare its genuine persisted state names')
            required_calls=len(c['folds'])*sum(v['actual_fit_calls'] for v in calls)+c['required_deployment_fit_calls']
            require(genuine_integer(c['required_deployment_fit_calls']) and c['maximum_total_counts']['fits']>=required_calls,'Finite fits budget must cover declared real fixed calls, not a generic constant')
            require(type(c['expected_workers']) is list and len({v['worker_id'] for v in c['expected_workers']})==len(c['expected_workers']) and sum(v['actual_fit_calls'] for v in c['expected_workers'])==sum(v['actual_fit_calls'] for v in calls),'Declared actual worker call accounting required')
            root_resources=self.resources(c)
            self.bindings(c['source_bindings']);self.bindings(c['input_bindings'])
            ready=self.read(c['source_ready_ref'])
            require('SOURCE_READY' in ready.get('status','') and ready.get('actual_fit_calls',ready.get('actual_fits'))==0,'SOURCE receipt must honestly remain zero actual')
            interface=c['runtime_interface'];require(interface['format'] in ('torch_stage_v1','graph_json_v1'),'Explicit reviewed persistence/process interface required')
            if interface['format']=='graph_json_v1':
                for key in ('science_ref','fit_worker_ref','cold_worker_ref'):
                    self.ref(interface[key]);require(c['source_bindings'].get(interface[key]['path'])==interface[key]['sha256'],'Actual graph interface source must be bound')
                require(ready.get('science_sha256')==interface['science_ref']['sha256'],'Exact actual graph SOURCE science field required')
                require(type(interface['cold_script_argv_index']) is int and type(interface['cold_attempt_argv_index']) is int,'Explicit real positional cold script/attempt interface required')
                require(all(type(interface[k]) is int and interface[k]>=0 for k in ('fit_script_argv_index','cold_script_argv_index','cold_attempt_argv_index','state_arm_argv_index','state_stage_argv_index')),'Explicit nonnegative native argv indices required')
                require(set(interface['source_arm_names'])=={'control','child'} and len(set(interface['source_arm_names'].values()))==2 and set(interface['source_stage_names'])=={'selection','refit'} and len(set(interface['source_stage_names'].values()))==2,'Actual source arm/stage names must be explicitly mapped, not renamed evidence')
                require(interface['row_identity_encoding'] in ('decimal_row_index','identity_string'),'Declared non-label native row identity encoding required')
                persistence=interface['persistence']
                require(persistence['status']=='MODEL_INPUT_EXPECTED_CURVES_SAVED_BEFORE_COLD' and persistence['files_key']=='files' and persistence['diagnostics_are_persisted_receipt'] is True,'Declared actual JSON graph persist-first interface required')
                require(set(persistence['state_files'])=={'MODEL.json','INPUT.npz','EXPECTED.npy','CURVES.json','SETTINGS.json'} and persistence['model_filename']=='MODEL.json','Exact genuine JSON graph files, no invented epoch/terminal model')
            else:
                require(ready.get('source_sha256')==c['numeric_source_sha256'] and ready.get('wrapper_sha256')==c['wrapper_sha256'],'Exact SOURCE identity required')
                require(c['numeric_source_sha256'] in c['source_bindings'].values() and c['wrapper_sha256'] in c['source_bindings'].values() and c['helper_sha256'] in c['source_bindings'].values(),'Core/wrapper/helper must be real bound files')
            ids=self.read(c['test_ids_ref'])
            require(type(ids) is list and len(ids)==322 and len(set(ids))==322 and all(type(i) is str and i.startswith('R2S2_TEST_') for i in ids),'322 distinct target-free V2 IDs required')
            recipe_sha=canonical(c['recipe']);structure_sha=canonical(scientific)
            registry=self.registry()
            require(structure_sha not in registry['stopped_structures'],'STOP fixed structure: seed/lr/clock rotation is not a new mechanism')
            previous=registry['recipes'].get(c['recipe_id'])
            require(previous is None or previous==recipe_sha,'Frozen recipe ID cannot change seed/lr/clock')
            s=dict(schema='release_state_v1',experiment_id=experiment,state='SOURCE_READY',stopped=False,stop_reason=None,held=False,hold_reason=None,candidate_created=False,
              configuration_sha256=canonical(c),recipe_sha256=recipe_sha,structural_recipe_sha256=structure_sha,
              created_utc=self.now().isoformat(),deadline_asia_shanghai=None if deadline is None else deadline.isoformat(),timezone='Asia/Shanghai',notimedwindow=deadline is None,
              stage_utc={name:None for name in STAGES},receipts={},folds={},actual_counts={k:0 for k in c['maximum_total_counts']},events=[],deadline_checkpoints={},initial_root_resource_settings=root_resources)
            s['stage_utc']['SOURCE_READY']=self.now().isoformat();self.event(s,'SOURCE_READY',evidence=c['source_ready_ref'])
            registry['recipes'][c['recipe_id']]=recipe_sha;store(self.home/'REGISTRY.json',registry)
            store(path,c);store(self.state_path(experiment),s);return s
        finally:lock.unlink()
    def envelope(self,c,s,ref,kind):
        item=self.read(ref)
        require(item.get('kind')==kind and item.get('experiment_id')==c['experiment_id'],'Receipt kind/experiment identity; old IC01/source is not new fit')
        require(item.get('recipe_sha256')==s['recipe_sha256'] and item.get('configuration_sha256')==s['configuration_sha256'],'Receipt frozen recipe/configuration drift')
        require(item.get('source_bindings')==c['source_bindings'],'Receipt source bindings differ')
        self.bindings(item['source_bindings']);return item
    def counters(self,c,diagnostics,actual_fit_calls=1):
        values={}
        for key,name in c['counter_fields'].items():
            value=0 if name is None else diagnostics[name]
            require(genuine_integer(value),'Missing/genuine source counter '+key);values[key]=value
        require(genuine_integer(actual_fit_calls),'Genuine actual fit call accounting required')
        if actual_fit_calls==0:require(values['supervised_updates']==values['weight_updates']==values['primary_vjps']==values['weight_vjps']==0,'Zero-fit control must not hide optimizer/training VJP work')
        result=dict(fits=actual_fit_calls,supervised_updates=values['supervised_updates'],weight_updates=values['weight_updates'],training_vjps=values['primary_vjps']+values['weight_vjps'],extra_vjps=values['extra_vjps'])
        for key,name in c.get('additional_counter_fields',{}).items():
            value=diagnostics[name];require(genuine_integer(value),'Missing/genuine additional source counter '+key);result[key]=value
        return result
    def add_counts(self,c,s,new):
        total={k:s['actual_counts'][k]+new[k] for k in c['maximum_total_counts']}
        s['actual_counts']=total
        if not all(total[k]<=c['maximum_total_counts'][k] for k in total):raise BudgetExhausted('Verified actual source-work finite budget exceeded')
    def process_source(self,c,identity,role):
        interface=c['runtime_interface']
        require(type(identity.get('pid')) is int and identity['pid']>0 and finite_number(identity.get('create_time')) and type(identity.get('executable')) is str and bool(identity['executable']) and type(identity.get('cmdline')) is list and bool(identity['cmdline']) and identity['cmdline'][0]==identity['executable'],'Actual PID/create/executable/exact command identity required')
        if interface['format']=='graph_json_v1':
            require(identity.get('source_sha256')==interface['science_ref']['sha256'] and identity.get('helper_sha256')==interface[role+'_worker_ref']['sha256'],'Exact graph science and actual '+role+' worker drift')
            index=interface[role+'_script_argv_index'];require(len(identity['cmdline'])>index and Path(identity['cmdline'][index]).resolve()==self.ref(interface[role+'_worker_ref']),'Exact actual graph worker entrypoint required')
            cmd=identity['cmdline'];require('--reservation-token' in cmd and len(cmd)==cmd.index('--reservation-token')+2 and type(cmd[-1]) is str and bool(cmd[-1]),'Actual native worker reservation token argv required')
        else:require(identity.get('source_sha256')==c['wrapper_sha256'] and identity.get('helper_sha256')==c['helper_sha256'],'Exact source/helper drift')
    def process_state(self,c,identity,arm,stage):
        interface=c['runtime_interface'];cmd=identity['cmdline']
        require(cmd[interface['state_arm_argv_index']]==interface['source_arm_names'][arm] and cmd[interface['state_stage_argv_index']]==interface['source_stage_names'][stage],'Exact native process arm/stage identity mismatch')
    def cold(self,c,item,earliest,identities):
        receipt=self.read(item['receipt']);launch=self.read(item['launch']);start=self.read(item['start'])
        identity=receipt['identity'];keys=('pid','create_time','executable','cmdline')
        require(all(k in identity and launch.get(k)==identity[k] and start.get(k)==identity[k] for k in keys),'Fresh cold START/LAUNCH/RECEIPT exact identity mismatch')
        key=canonical({k:identity[k] for k in keys});require(key not in identities,'Replayed cold process identity');identities.add(key)
        require(finite_number(identity['create_time']) and earliest<=identity['create_time']<=self.now().timestamp(),'Cold predates fit exit/admission or claims future process birth')
        self.process_source(c,identity,'cold');interface=c['runtime_interface'];native=interface['format']=='graph_json_v1'
        if native:
            require(receipt.get('status')=='ONE_FRESH_REAL_STATE_EXACT' and receipt.get('actual_fit_calls')==0 and receipt.get('model_restores')==1 and receipt.get('query_truth_decoded')==0,'Actual target-free graph zero-fit one-restore cold receipt required')
            require(all(receipt.get(k) is True for k in ('order_exact','batch_exact','fresh_exact')) and receipt.get('science_sha256')==interface['science_ref']['sha256'],'Actual graph cold exactness/source assertions required')
        else:require(receipt.get('target_free') is True and receipt.get('new_fit_calls')==0,'Cold must be actual target-free zero-fit reload')
        require(item['same_order_fresh_cold_exact'] is True,'Actual cold equality qualification absent')
        fields=[('model_sha256','model'),('input_sha256','input'),('fresh_sha256' if native else 'output_sha256','output')]
        if native:fields += [('expected_sha256','expected'),('persisted_sha256','persisted')]
        for field,ref in fields:
            self.ref(item[ref]);require(receipt[field]==item[ref]['sha256'],'Cold bound '+ref+' mismatch')
        self.ref(item['expected']);require(item['expected']['sha256']==item['output']['sha256'],'Fresh cold output differs from persisted expected bytes')
        if native:
            cmd=identity['cmdline'];script=interface['cold_script_argv_index'];attempt=interface['cold_attempt_argv_index']
            require(len(cmd)>max(script,attempt) and Path(cmd[script]).resolve()==self.ref(interface['cold_worker_ref']) and cmd[attempt]==self.ref(item['receipt']).parent.name,'Actual graph cold entrypoint and fresh attempt directory must match exact argv')
            require('--reservation-token' in cmd and len(cmd)==cmd.index('--reservation-token')+2 and type(cmd[-1]) is str and bool(cmd[-1]),'Exact actual cold reservation token argv required')
            persisted=self.read(item['persisted']);files=persisted[interface['persistence']['files_key']]
            for key,name in [('model','MODEL.json'),('input','INPUT.npz'),('expected','EXPECTED.npy')]:
                require(files.get(name)==item[key]['sha256'] and self.ref(item[key]).parent==self.ref(item['persisted']).parent,'Cold state inputs must be the exact saved model/input/expected from one persist-first receipt')
        else:require('--cold' in identity['cmdline'] and receipt.get('attempt_id') and receipt['attempt_id'] in identity['cmdline'],'Fresh actual attempt argv required')
        return item['model']['sha256']
    def fit(self,c,s,item):
        fold=item['fold'];require(fold in c['folds'] and fold not in s['folds'],'Unexpected/duplicate fold; no fit retry')
        require(item['same_fold_parent_recipe_sha256']==c['parent_recipe_sha256'] and item['exact_control_recipe_sha256']==c['control_recipe_sha256'],'Same-fold parent/exact control identity required')
        require(item['support_ref']==c['fold_support_refs'][fold],'Exact fixed fold support/partition binding required');self.ref(item['support_ref'])
        require(item['outer_labels_decoded'] is False and item['official_feedback_used_for_fit'] is False and item['external_data_or_weights_used'] is False,'Fit data/feedback boundary')
        admitted=timestamp(s['stage_utc']['ADMITTED']).timestamp();finished=[]
        expected_workers={v['worker_id']:v['actual_fit_calls'] for v in c['expected_workers']}
        require(len(item['fit_workers'])==len(expected_workers) and {v['worker_id'] for v in item['fit_workers']}==set(expected_workers),'Exactly declared actual finite workers required')
        for worker in item['fit_workers']:
            start=self.read(worker['start']);launch=self.read(worker['launch']);complete=self.read(worker['complete'])
            require(all(start.get(k)==launch.get(k) for k in ('pid','create_time','executable','cmdline')),'Fit exact START/LAUNCH identity mismatch')
            require(admitted<=start['create_time']<=self.now().timestamp(),'Old/future fit cannot be adopted as new execution');self.process_source(c,start,'fit')
            require(complete.get('actual_fit_calls')==expected_workers[worker['worker_id']],'Declared actual worker call count required')
            if c['runtime_interface']['format']=='graph_json_v1':
                require(complete.get('query_truth_decoded')==0 and complete.get('identity')==start,'Actual graph complete identity and query-truth boundary required')
            else:require(complete.get('outer_labels_decoded') is False,'Actual worker outer boundary required')
            require(worker['exit_proven'] is True,'Both fit workers must actually exit before cold');finished.append(self.ref(worker['complete']).stat().st_mtime)
        support,partitions=self.support(c,fold)
        total={k:0 for k in c['maximum_total_counts']};models=set();model_paths=set();stage_ids=set();persisted_refs=set()
        calls={(v['arm'],v['stage']):v['actual_fit_calls'] for v in c['expected_fixed_calls']}
        require(len(item['stages'])==len(calls),'Exactly declared actual persisted fixed state calls required')
        for stage in item['stages']:
            key=(stage['arm'],stage['stage']);require(key not in stage_ids and key in calls,'Distinct declared actual arm/stage evidence');stage_ids.add(key)
            require(stage['actual_fit_calls']==calls[key],'Actual state fit calls must match the frozen call declaration')
            persisted=self.read(stage['persisted']);diagpath=self.ref(stage['diagnostics']);diag=json_read(diagpath)
            names=c['state_names_by_arm'][stage['arm']][stage['stage']]
            interface=c['runtime_interface'];native=interface['format']=='graph_json_v1';base=self.ref(stage['persisted']).parent
            if native:
                declaration=interface['persistence'];require(len(names)==1,'A genuine JSON graph call persists one actual state')
                require(persisted['status']==declaration['status'] and persisted['actual_fit_calls']==stage['actual_fit_calls'] and persisted['query_truth_decoded']==0 and persisted['science_sha256']==interface['science_ref']['sha256'],'Actual JSON graph persist-first source/call/target boundary required')
                files=persisted[declaration['files_key']];needed=set(declaration['state_files']);modelnames=[declaration['model_filename']]
                require(stage['diagnostics']==stage['persisted'],'Actual graph diagnostics are the same self-counter PERSISTED receipt; do not fabricate a self-hash file')
                require(stage['persisted']['sha256'] in {v['complete']['sha256'] for v in item['fit_workers']},'Actual graph persisted state must bind one completed worker')
                self.process_state(c,persisted['identity'],stage['arm'],stage['stage'])
                persisted_refs.add(stage['persisted']['sha256'])
            else:
                require(persisted['status']=='SUCCESSFUL_STAGE_PERSISTED' and persisted['stage']==stage['stage'],'Persist-first stage receipt required')
                files=persisted['file_sha256'];needed={stage['stage']+tail for tail in ('_CURVES.json','_DIAGNOSTICS.json','_SETTINGS.json')}|{name+tail for name in names for tail in ('.pt','_INPUT.npz','_EXPECTED.npy')};modelnames=[name+'.pt' for name in names]
            require(needed.issubset(files),'Incomplete actual model/input/expected/curve persistence')
            for name,digest in files.items():
                p=(base/name).resolve();require(p.is_relative_to(base.resolve()) and p.is_file() and sha(p)==digest,'Persisted artifact drift')
            if not native:require(files[diagpath.name]==stage['diagnostics']['sha256'],'Diagnostics not bound to returned persisted stage')
            models.update(files[name] for name in modelnames)
            model_paths.update(str((base/name).resolve()) for name in modelnames)
            fit_rows,eval_rows=partitions[stage['stage']]
            if native:
                settings=json_read(base/'SETTINGS.json');self.process_state(c,persisted['identity'],stage['arm'],stage['stage'])
                require(settings['arm']==interface['source_arm_names'][stage['arm']] and settings['stage']==interface['source_stage_names'][stage['stage']],'Saved actual native settings arm/stage mismatch')
                boundary=persisted['stage_boundary'];encoding=interface['row_identity_encoding']
                def row_ids(values):
                    require(type(values) is list and len(values)==len(set(values)),'Actual distinct native boundary IDs required')
                    require(all(type(v) is int and v>=0 for v in values) if encoding=='decimal_row_index' else all(type(v) is str for v in values),'Native row encoding drift')
                    return {str(v) for v in values}
                require(row_ids(boundary['fit_ids'])==fit_rows and row_ids(boundary['query_ids'])==self.ids(support['inner_eval_rows'] if stage['stage']=='selection' else support['outer_eval_rows']),'Actual persisted native fit/query rows differ from the frozen fold support')
            graph=self.graph(c,stage['training_graph'],fit_rows,eval_rows,stage['arm'])
            require({m['model_ref']['sha256'] for m in graph['members']}<=set(files.values()),'Graph members do not match actual persisted stage models')
            counts=self.counters(c,diag,stage['actual_fit_calls'])
            for k in total:total[k]+=counts[k]
        if c['runtime_interface']['format']=='graph_json_v1':require(persisted_refs=={v['complete']['sha256'] for v in item['fit_workers']},'Exactly one real completed graph worker per persisted state')
        require(len(item['cold_states'])==len(model_paths),'Every actual persisted model state needs one distinct fresh cold; no invented terminal states')
        identities=set();coldmodels=[self.cold(c,v,max(finished),identities) for v in item['cold_states']]
        prior_identities={identity for v in s['folds'].values() for identity in v['cold_process_identity_hashes']}
        require(not identities&prior_identities,'Second fold reuses previous fresh-cold process evidence')
        require(set(coldmodels)==models,'Cold states do not cover the persisted models')
        require({str(self.ref(v['model'])) for v in item['cold_states']}==model_paths,'Cold labels must cover every exact actual persisted state path')
        if c['runtime_interface']['format']=='graph_json_v1':
            for state in item['cold_states']:
                cold_identity=self.read(state['receipt'])['identity'];saved=self.read(state['persisted'])['identity'];interface=c['runtime_interface']
                require(all(cold_identity['cmdline'][interface[k]]==saved['cmdline'][interface[k]] for k in ('state_arm_argv_index','state_stage_argv_index')),'Cold actual arm/stage must match its saved native fit state')
        evidence=self.read(item['metric_evidence']['ref']);metrics={}
        for role in ('parent','control','child'):
            metrics[role]=pointer(evidence,item['metric_evidence']['pointers'][role]);require(finite_number(metrics[role]) and metrics[role]>=0,'Actual finite lower-is-better local metric required')
        require(item['metric_name']==c['metric_name'] and item['metric_scope']=='reused_fold_local_not_official','Metric semantics mismatch; no official-score proxy')
        self.add_counts(c,s,total)
        gain_parent=metrics['parent']-metrics['child'];gain_control=metrics['control']-metrics['child']
        return dict(metrics=metrics,gain_vs_same_fold_parent=gain_parent,gain_vs_exact_control=gain_control,
          dual_comparator_pass=gain_parent>c['minimum_gain'] and gain_control>c['minimum_gain'],counts=total,
          evidence=item['metric_evidence']['ref'],support_ref=item['support_ref'],cold_process_identity_hashes=sorted(identities))
    def package(self,c,s,item):
        require(item['dataset_version']=='synthetic_round2_v2' and item['source_recipe_sha256']==s['recipe_sha256'],'Package fixed V2 recipe required')
        deployment=item['deployment'];require(deployment['recipe_sha256']==s['recipe_sha256'] and deployment['fit_after_transfer_qualification'] is True,'Actual fixed recipe deployment fit required')
        diagnostic=self.read(deployment['diagnostics']);native=c['runtime_interface']['format']=='graph_json_v1'
        if native:
            boundary=diagnostic['stage_boundary'];values=boundary['fit_ids'];encoding=c['runtime_interface']['row_identity_encoding']
            require(type(values) is list and len(values)==2754 and len(set(values))==2754 and all(type(v) is int and v>=0 for v in values) if encoding=='decimal_row_index' else type(values) is list and len(values)==2754 and len(set(values))==2754 and all(type(v) is str for v in values),'Exact genuine full2754 native deployment fit identities required')
            require({str(v) for v in values}==self.ids(c['training_rows_ref']),'Actual native deployment training rows differ from the frozen V2 universe')
            worker=deployment['fit_worker'];start=self.read(worker['start']);launch=self.read(worker['launch']);complete=self.read(worker['complete']);self.process_source(c,start,'fit')
            require(all(start.get(k)==launch.get(k) for k in ('pid','create_time','executable','cmdline')) and complete.get('identity')==start and worker['complete']==deployment['diagnostics'],'Actual fullfit START/LAUNCH/complete/diagnostics identity required')
            require(timestamp(s['stage_utc']['TRANSFER_QUALIFIED']).timestamp()<=start['create_time']<=self.now().timestamp() and worker['exit_proven'] is True and complete['query_truth_decoded']==0 and complete['actual_fit_calls']==deployment['actual_fit_calls'],'Actual native fullfit must begin after qualification and exit before fresh cold')
        else:require(diagnostic['fit_rows']==2754,'Full2754 current-V2 deployment fit required')
        require(deployment['actual_fit_calls']==c['required_deployment_fit_calls'],'Declared genuine deployment fit calls required')
        self.ref(deployment['model']);counts=self.counters(c,diagnostic,deployment['actual_fit_calls']);self.add_counts(c,s,counts)
        rows=self.ids(c['training_rows_ref']);trained=self.graph(c,deployment['training_graph'],rows,set(),'child')
        served=self.graph(c,item['serving_graph'],rows,set(),'child')
        require(canonical(trained)==canonical(served),'Actual deployment training/serving graph, member models or calibration parameters differ')
        require(deployment['model']['sha256'] in {m['model_ref']['sha256'] for m in trained['members']},'Package model absent from trained/deployed graph')
        require(deployment['outer_or_test_labels_decoded'] is False and deployment['official_feedback_used_for_fit'] is False,'Deployment no test/official target fit')
        earliest=timestamp(s['stage_utc']['TRANSFER_QUALIFIED']).timestamp()
        if native:
            require(deployment['cold']['persisted']==deployment['diagnostics'],'Native deployment cold must bind its actual fullfit self-counter persistence')
            earliest=max(earliest,self.ref(deployment['fit_worker']['complete']).stat().st_mtime)
        identities=set();model=self.cold(c,deployment['cold'],earliest,identities)
        require(model==deployment['model']['sha256'],'Cold deployment model mismatch')
        package=self.ref(item['zip']);expected_ids=self.read(c['test_ids_ref'])
        with zipfile.ZipFile(package) as z:
            require(z.namelist()==['result.csv'],'ZIP root must contain only result.csv')
            data=z.read('result.csv');require(hashlib.sha256(data).hexdigest()==item['csv_sha256'],'CSV actual bytes hash mismatch')
            rows=list(csv.reader(io.StringIO(data.decode('utf-8-sig'),newline='')))
        require(rows and rows[0]==['sample_id','pred_tap_iron','pred_tap_time_len'] and len(rows)==323,'322-row V2 three-column schema required')
        ids=[]
        for row in rows[1:]:
            require(len(row)==3,'CSV row column mismatch');ids.append(row[0])
            values=[float(row[1]),float(row[2])];require(all(math.isfinite(v) and v>=0 for v in values),'Finite nonnegative prediction values required')
        require(len(set(ids))==322 and set(ids)==set(expected_ids),'Package exact322V2 IDs missing/duplicated/old version')
        require(c['deadline_asia_shanghai'] is None or self.now()<timestamp(c['deadline_asia_shanghai']),'Package verified after hard user deadline')
        return dict(zip=item['zip'],csv_sha256=item['csv_sha256'],row_count=322,columns=rows[0],deployment_model=deployment['model'],deployment_cold_receipt=deployment['cold']['receipt'])
    def advance(self,experiment,stage,evidence_ref):
        lock=self.lock();c=s=original=None
        try:
            c,s=self.configuration(experiment);require(not s['stopped'],'STOP recipe is terminal; no automatic rescue')
            original=copy.deepcopy(s)
            require(c['deadline_asia_shanghai'] is None or self.now()<timestamp(c['deadline_asia_shanghai']),'Hard user deadline expired')
            current=s['state'];require(stage in STAGES[1:],'Unknown transition')
            expected={'REVIEWED':'SOURCE_READY','ADMITTED':'REVIEWED','FIT_COMPLETE':'ADMITTED','TRANSFER_QUALIFIED':'FIT_COMPLETE','PACKAGE_VERIFIED':'TRANSFER_QUALIFIED'}[stage]
            require(current==expected or stage=='FIT_COMPLETE' and current=='FIT_COMPLETE','Out-of-order/incomplete transition')
            item=self.envelope(c,s,evidence_ref,stage)
            if s.get('held'):
                require(item.get('root_authorized_zero_fit_evidence_repair') is True,'HOLD requires explicit root zero-fit evidence repair; never automatic fit retry')
                if stage=='FIT_COMPLETE':
                    require(all(self.read(v['start'])['create_time']<=timestamp(s['first_hold_utc']).timestamp() for v in item['fit_workers']),'HOLD repair cannot introduce a new fit process')
            if stage=='REVIEWED':
                require(item['source_approved'] is True and item['runtime_approved'] is True and item['root_read_source_and_peer'] is True,'Actual independent source/runtime review and root read required')
                refs=[item['source_peer_review'],item['runtime_peer_review'],item['root_review']]
                require(len({v['path'] for v in refs})==3,'Independent/root evidence must be distinct')
                for ref in refs:self.read(ref)
            elif stage=='ADMITTED':
                resources=self.read(item['resource_observation']);require(item['maximum_total_counts']==c['maximum_total_counts'],'Admitted finite budget differs')
                root_resources=self.resources(c,resources['logical_cores']);s['admitted_root_resource_settings']=root_resources
                require(resources['free_gib']>=5.9 and resources['free_gib']-resources['outstanding_reserved_gib']-1.4>=5.,'Measured RAM admission insufficient')
                require(resources['busy_cores']+resources['pending_native_workers']+1<=c['resource_contract']['total_core_cap'],'Measured root-authorized CPU admission insufficient')
                require(timestamp(resources['observed_utc'])<=self.now() and (self.now()-timestamp(resources['observed_utc'])).total_seconds()<=30,'Fresh measured resource observation required')
                require(item['root_authorized_finite_fit'] is True and item['automatic_fit_retry'] is False,'Root finite fit/no retry admission required')
            elif stage=='FIT_COMPLETE':
                result=self.fit(c,s,item);s['folds'][item['fold']]=dict(receipt=evidence_ref,**result)
            elif stage=='TRANSFER_QUALIFIED':
                require(set(s['folds'])==set(c['folds']),'Second fixed reused fold missing; incomplete is not qualified')
                require(all(v['dual_comparator_pass'] for v in s['folds'].values()),'Each fold must beat SAMEFOLD parent AND EXACT control')
                require(item['fold_receipts']=={k:v['receipt'] for k,v in s['folds'].items()},'Transfer review must hash-bind both actual folds')
                require(item['fixed_recipe_replication'] is True and item['root_reviewed_actual_evidence'] is True and item['new_seed_lr_or_clock_search'] is False,'Fixed replication only; no recipe rescue')
                self.read(item['independent_transfer_review'])
            elif stage=='PACKAGE_VERIFIED':s['package']=self.package(c,s,item)
            s['state']=stage;s['receipts'].setdefault(stage,[]).append(evidence_ref)
            s['held']=False;s['hold_reason']=None
            s.pop('first_hold_utc',None)
            if s['stage_utc'][stage] is None:s['stage_utc'][stage]=self.now().isoformat()
            self.event(s,stage,evidence=evidence_ref,actual_counts=dict(s['actual_counts']))
            if stage=='FIT_COMPLETE' and not s['folds'][item['fold']]['dual_comparator_pass']:
                self.stop(c,s,'NEGATIVE_FIXED_RECIPE_DUAL_COMPARATOR_FAILED',evidence_ref)
            else:
                s['candidate_created']=stage=='PACKAGE_VERIFIED';store(self.state_path(experiment),s)
            return s
        except Exception as error:
            if c is not None and s is not None and not s['stopped']:
                if isinstance(error,BudgetExhausted):self.stop(c,s,'VERIFIED_ACTUAL_BUDGET_EXHAUSTED: '+str(error),evidence_ref)
                else:self.hold(c,original or s,type(error).__name__+': '+str(error),evidence_ref)
            elif s is None and self.state_path(experiment).exists():
                previous=json_read(self.state_path(experiment))
                if not previous.get('stopped'):self.hold(dict(experiment_id=experiment),previous,'Configuration/evidence invalid: '+str(error),evidence_ref)
            raise
        finally:lock.unlink()
    def observe_existing_graph_negative(self,experiment,report_ref,pair_ref):
        """Observes an already executed external result; cannot admit or adopt it."""
        lock=self.lock()
        try:
            require(not self.config_path(experiment).exists() and not self.state_path(experiment).exists(),'External result observation cannot be mixed into an initialized/admitted experiment')
            report=self.read(report_ref);pair=self.read(pair_ref)
            require(report['status']=='COMPLETE_LOCAL_FIXED_DEV0_GRAPH_PAIR' and report['result_class']=='VALID_LOCAL_NEGATIVE' and report['complete'] is True and report['boundary_pass'] is True and report['matched_comparison_pass'] is True,'Complete valid local graph negative metadata required')
            require(report['pair_complete_sha256']==pair_ref['sha256'] and pair['status']=='FIXED_PAIR_SAVED_AND_FOUR_FRESH_STATES_VERIFIED','Report must bind the actual completed native graph pair receipt')
            require(report['actual_fit_calls']==pair['fit_calls']==4 and report['fresh_states']==pair['fresh_states']==4 and report['sparse_solves']==pair['sparse_solves']==2 and report['va_truth_decoded']==0 and report['official_gain'] is False,'Actual external counts/boundaries required; never convert source readiness into execution')
            metrics={role:report['metrics'][key]['Time_mae_min'] for role,key in [('parent','parent'),('control','onehop_raw_labels'),('child','screened_multihop_labels')]}
            require(all(finite_number(v) and v>=0 for v in metrics.values()) and not(metrics['child']<metrics['parent'] and metrics['child']<metrics['control']),'External completed pair must genuinely fail the same-parent/exact-control comparisons')
            value=dict(schema='external_negative_observation_v1',status='VALID_LOCAL_NEGATIVE_NOT_ADOPTED',evidence=report_ref,pair_complete=pair_ref,metrics=metrics,external_actual_fit_calls=4,external_fresh_states=4,pipeline_adopted_fit_calls=0,pipeline_initialized=False,pipeline_admission_before_execution=False,posthoc_admission_forbidden=True,new_fit_calls_by_observer=0,candidate_created=False,zip=None,observed_utc=self.now().isoformat(),official_gain_established=False,reason='Executed under its original root gate before pipeline integration; metadata observation only. Negative forbids replication/fullfit/candidate. No SOURCE/ADMITTED/FIT_COMPLETE pipeline transition fabricated.')
            store(self.state_path(experiment).with_name('EXTERNAL_OBSERVATION.json'),value);return value
        finally:lock.unlink()
    def readiness(self,experiment):
        lock=self.lock()
        try:
            try:c,s=self.configuration(experiment)
            except Exception as error:
                state_path=self.state_path(experiment)
                state=json_read(state_path) if state_path.exists() else dict(state='UNINITIALIZED',candidate_created=False,events=[])
                state['candidate_created']=False;state['held']=True;state['hold_reason']='Readiness identity/configuration failure: '+str(error)
                self.event(state,'READINESS_ENGINEERING_HOLD',reason=state['hold_reason'])
                if state_path.exists():store(state_path,state)
                out=dict(status='NOT_READY',state=state['state'],stopped=state.get('stopped',False),held=True,candidate_created=False,zip=None,reason=state['hold_reason'],experiment_id=experiment,observed_utc=self.now().isoformat(),deadline_asia_shanghai=state.get('deadline_asia_shanghai'),timezone='Asia/Shanghai',actual_counts=state.get('actual_counts'),pipeline_adopted_fit_calls=state.get('actual_counts',{}).get('fits',0),automatic_fit_retry=False)
                pending=self.state_path(experiment).with_name('EXTERNAL_OBSERVATION.json')
                if pending.exists():
                    try:
                        observation=json_read(pending);self.ref(observation['evidence']);self.ref(observation['pair_complete']);out['external_observation']=observation
                    except Exception as observation_error:out['external_observation_invalid']=str(observation_error)
                store(state_path.with_name('READINESS.json'),out);return out
            now=self.now();remaining=None if c['deadline_asia_shanghai'] is None else (timestamp(c['deadline_asia_shanghai'])-now).total_seconds()
            ready=s['state']=='PACKAGE_VERIFIED' and s['candidate_created'] and not s['stopped'] and not s.get('held',False)
            reason='Verified actual fixed-recipe ZIP exists' if ready else s.get('hold_reason') or s['stop_reason'] or 'Required actual transfer/package stages incomplete'
            if ready:
                try:self.ref(s['package']['zip'])
                except Exception as error:
                    self.hold(c,s,'Package artifact missing/drift after verification: '+str(error));ready=False;reason=s['hold_reason']
            status='READY_ZIP' if ready else 'NOT_READY'
            for minute in (10,5):
                name='T_MINUS_'+str(minute)+'_MINUTES'
                if remaining is not None and remaining<=minute*60 and name not in s['deadline_checkpoints']:
                    receipt=dict(status=status,observed_utc=now.isoformat(),scheduled_asia_shanghai=(timestamp(c['deadline_asia_shanghai'])-timedelta(minutes=minute)).astimezone(TZ).isoformat(),seconds_remaining=remaining,late_observation_seconds=max(0.,minute*60-remaining),reason=reason,zip=s.get('package',{}).get('zip') if ready else None)
                    s['deadline_checkpoints'][name]=receipt;self.event(s,'DEADLINE_CHECKPOINT',name=name,status=status)
            durations={}
            for a,b in zip(STAGES,STAGES[1:]):
                durations[a+'_TO_'+b]=None if s['stage_utc'][a] is None or s['stage_utc'][b] is None else (timestamp(s['stage_utc'][b])-timestamp(s['stage_utc'][a])).total_seconds()
            out=dict(status=status,state=s['state'],stopped=s['stopped'],held=s.get('held',False),reason=reason,candidate_created=ready,zip=s.get('package',{}).get('zip') if ready else None,
              experiment_id=experiment,recipe_sha256=s['recipe_sha256'],deadline_asia_shanghai=c['deadline_asia_shanghai'],timezone='Asia/Shanghai',
              observed_utc=now.isoformat(),seconds_remaining=remaining,deadline_missed=remaining is not None and remaining<0,notimedwindow=remaining is None,deadline_checkpoints=s['deadline_checkpoints'],stage_utc=s['stage_utc'],stage_wall_seconds=durations,actual_counts=s['actual_counts'],
              fold_evidence_kind='reused_development_not_pristine',official_gain_established=False,source_is_not_fit=True,automatic_fit_retry=False)
            store(self.state_path(experiment),s);store(self.state_path(experiment).with_name('READINESS.json'),out);return out
        finally:lock.unlink()

def replay_legacy_failures(root=R,home=None):
    """Read real prior failure metadata; never interpret it as a new fit receipt."""
    root=Path(root);rows=[]
    recipes=[('reviews/METABALANCE_ROOT_ENGINEERING_RESULT_REVIEW.json','matched_fixed26_inner_Time_min',('parent','raw','metabalance')),
      ('reviews/EPISODIC_ROOT_ENGINEERING_RESULT_REVIEW.json','summary',('parent_inner_min','unadapted_inner_min','adapted_inner_min'))]
    for relative,section,keys in recipes:
        p=root/relative;v=json_read(p);m=v[section];parent,control,child=[m[k] for k in keys]
        require(all(finite_number(n) for n in (parent,control,child)),'Replay finite genuine local metrics')
        passed=child<parent and child<control
        require(not passed,'Expected actual negative fixture unexpectedly positive; stop replay')
        rows.append(dict(artifact=dict(path=relative,sha256=sha(p)),status=v['status'],metrics=dict(parent=parent,control=control,child=child),
          beats_parent=child<parent,beats_exact_control=child<control,release_allowed=False,candidate_created=False,
          reason='Valid actual engineering evidence fails dual comparator; neither source completion nor weaker alternative comparator grants eligibility'))
    p=root/'model_dream/after_candidate_and_gradient_feedback/SOURCE_READY.json'
    if p.exists():
        v=json_read(p);rows.append(dict(artifact=dict(path=str(p.relative_to(root)),sha256=sha(p)),status=v['status'],actual_fits=v['actual_fits'],release_allowed=False,candidate_created=False,reason='SOURCE_READY zeroactual cannot substitute for FIT_COMPLETE'))
    p=root/'reviews/EPISODIC_FIXED12_DELEGATED_ACTUAL_REVIEW.json'
    v=json_read(p);parent=v['parent_inner_min'];child=v['fixed12_inner_min']
    require('parent0' in v['arms'] and 'unadapted12' in v['arms'] and finite_number(parent) and finite_number(child) and child>=parent,'Actual fixed12 reuseddev1 transfer negative must remain negative')
    rows.append(dict(artifact=dict(path=str(p.relative_to(root)),sha256=sha(p)),status=v['status'],metrics=dict(parent=parent,exact_control_parent0=parent,child=child),
      beats_parent=False,beats_exact_control=False,release_allowed=False,candidate_created=False,decision=v['decision'],
      reason='Actual locked12 transfer to reuseddev1 loses its same-fold parent0; dev0 source/fit gain cannot replace failed secondfold evidence'))
    report=dict(status='ACTUAL_PRIOR_FAILURE_METADATA_REPLAY_FAILCLOSED_PASS',replayed=rows,actual_fit_calls=0,numeric_imports=0,data_rows_decoded=0,model_loads=0,new_candidates=0,old_evidence_not_reclassified_new=True,completed_utc=utc_now().isoformat())
    store(Path(home or root/'release_pipeline')/'ACTUAL_FAILURE_REPLAY.json',report);return report

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('init');p.add_argument('--config',required=True)
    p=sub.add_parser('advance');p.add_argument('--experiment',required=True);p.add_argument('--stage',choices=STAGES[1:],required=True);p.add_argument('--receipt',required=True);p.add_argument('--sha256',required=True)
    p=sub.add_parser('readiness');p.add_argument('--experiment',required=True)
    p=sub.add_parser('observe-existing-graph-negative');p.add_argument('--experiment',required=True);p.add_argument('--report',required=True);p.add_argument('--report-sha256',required=True);p.add_argument('--pair',required=True);p.add_argument('--pair-sha256',required=True)
    p=sub.add_parser('replay-negative');p.add_argument('--legacy-root',default=str(LEGACY_R));args=ap.parse_args();pipe=Pipeline()
    if args.command=='init':result=pipe.initialize(json_read(args.config))
    elif args.command=='advance':result=pipe.advance(args.experiment,args.stage,dict(path=args.receipt,sha256=args.sha256))
    elif args.command=='readiness':result=pipe.readiness(args.experiment)
    elif args.command=='observe-existing-graph-negative':result=pipe.observe_existing_graph_negative(args.experiment,dict(path=args.report,sha256=args.report_sha256),dict(path=args.pair,sha256=args.pair_sha256))
    else:result=replay_legacy_failures(root=Path(args.legacy_root),home=pipe.home)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
