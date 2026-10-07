"""Offline evidence-gated release state machine. Never trains or submits.

Root/runner supplies hash-bound receipts. Source readiness is not execution.
Each fixed fold must beat its same-fold parent AND exact control. A second
reused fold is replication evidence, not pristine holdout or official gain.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse, csv, hashlib, io, json, math, os, uuid, zipfile

R=Path(__file__).resolve().parents[1]
STAGES=('SOURCE_READY','REVIEWED','ADMITTED','FIT_COMPLETE','TRANSFER_QUALIFIED','PACKAGE_VERIFIED')
COUNTS=('fits','supervised_updates','weight_updates','training_vjps','extra_vjps')
TZ=timezone(timedelta(hours=8),'Asia/Shanghai')
class Rejected(ValueError):pass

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
    def stop(self,c,s,reason,evidence=None):
        s['stopped']=True;s['stop_reason']=reason;s['candidate_created']=False
        self.event(s,'REJECTED_STOP_FROZEN_RECIPE',reason=reason,evidence=evidence)
        registry=self.registry();registry['stopped_structures'][s['structural_recipe_sha256']]=dict(experiment_id=c['experiment_id'],recipe_sha256=s['recipe_sha256'],reason=reason,utc=self.now().isoformat())
        store(self.home/'REGISTRY.json',registry);store(self.state_path(c['experiment_id']),s)
    def initialize(self,c):
        lock=self.lock()
        try:
            experiment=c['experiment_id'];path=self.config_path(experiment)
            require(not path.exists(),'Existing experiment: no duplicate initialization or fit retry')
            require(c['schema']=='release_configuration_v1' and c['dataset_version']=='synthetic_round2_v2','Fixed V2 configuration schema')
            require(c['timezone']=='Asia/Shanghai','Deadline timezone must be explicit Asia/Shanghai')
            deadline=datetime.fromisoformat(c['deadline_asia_shanghai'])
            require(deadline.tzinfo is not None and deadline.utcoffset()==timedelta(hours=8),'Explicit +08:00 user deadline required')
            require(deadline>self.now(),'Deadline already passed')
            require(c['deadline_authority']=='explicit_user_deadline','Cannot invent or roll a user deadline')
            require(type(c['folds']) is list and len(c['folds'])==2 and len(set(c['folds']))==2,'Exactly two distinct fixed reused folds required')
            require(c['fold_evidence_kind']=='reused_development_not_pristine','Do not relabel reused folds pristine')
            require(c['automatic_fit_retry'] is False and c['official_feedback_used_for_fit'] is False,'No fit retry or official-number optimization')
            require(type(c['recipe']) is dict and bool(c['recipe']['structure']) and c['recipe']['mechanism_id'],'Explicit fixed scientific mechanism required')
            require(genuine_integer(c['recipe']['seed']) and finite_number(c['minimum_gain']) and c['minimum_gain']>=0,'Frozen seed and nonnegative dual comparator margin required')
            require(type(c['counter_fields']) is dict and set(c['counter_fields'])=={'supervised_updates','weight_updates','primary_vjps','weight_vjps','extra_vjps'},'Declared source counter interface required')
            require(set(c['maximum_total_counts'])==set(COUNTS) and all(genuine_integer(v) for v in c['maximum_total_counts'].values()),'Finite full pipeline fit/VJP caps required')
            require(c['maximum_total_counts']['extra_vjps']==0 and c['maximum_total_counts']['fits']>=9,'Two four-call folds plus bounded deployment fit required')
            require(c['resource_contract']==dict(native_threads=1,interop_threads=1,preimport_gib=5.9,runtime_reserve_gib=5.,total_core_cap=20,unknown_worker_gib=1.4),'Frozen resource profile required')
            self.bindings(c['source_bindings']);self.bindings(c['input_bindings'])
            ready=self.read(c['source_ready_ref'])
            require('SOURCE_READY' in ready.get('status','') and ready.get('actual_fit_calls',ready.get('actual_fits'))==0,'SOURCE receipt must honestly remain zero actual')
            require(ready.get('source_sha256')==c['numeric_source_sha256'] and ready.get('wrapper_sha256')==c['wrapper_sha256'],'Exact SOURCE identity required')
            require(c['numeric_source_sha256'] in c['source_bindings'].values() and c['wrapper_sha256'] in c['source_bindings'].values() and c['helper_sha256'] in c['source_bindings'].values(),'Core/wrapper/helper must be real bound files')
            ids=self.read(c['test_ids_ref'])
            require(type(ids) is list and len(ids)==322 and len(set(ids))==322 and all(type(i) is str and i.startswith('R2S2_TEST_') for i in ids),'322 distinct target-free V2 IDs required')
            recipe_sha=canonical(c['recipe']);structure_sha=canonical(dict(mechanism_id=c['recipe']['mechanism_id'],structure=c['recipe']['structure']))
            registry=self.registry()
            require(structure_sha not in registry['stopped_structures'],'STOP fixed structure: seed/lr/clock rotation is not a new mechanism')
            previous=registry['recipes'].get(c['recipe_id'])
            require(previous is None or previous==recipe_sha,'Frozen recipe ID cannot change seed/lr/clock')
            s=dict(schema='release_state_v1',experiment_id=experiment,state='SOURCE_READY',stopped=False,stop_reason=None,candidate_created=False,
              configuration_sha256=canonical(c),recipe_sha256=recipe_sha,structural_recipe_sha256=structure_sha,
              created_utc=self.now().isoformat(),deadline_asia_shanghai=deadline.isoformat(),timezone='Asia/Shanghai',
              stage_utc={name:None for name in STAGES},receipts={},folds={},actual_counts={k:0 for k in COUNTS},events=[],deadline_checkpoints={})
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
    def counters(self,c,diagnostics):
        values={}
        for key,name in c['counter_fields'].items():
            value=0 if name is None else diagnostics[name]
            require(genuine_integer(value),'Missing/genuine source counter '+key);values[key]=value
        return dict(fits=1,supervised_updates=values['supervised_updates'],weight_updates=values['weight_updates'],training_vjps=values['primary_vjps']+values['weight_vjps'],extra_vjps=values['extra_vjps'])
    def add_counts(self,c,s,new):
        total={k:s['actual_counts'][k]+new[k] for k in COUNTS}
        require(all(total[k]<=c['maximum_total_counts'][k] for k in COUNTS),'Finite actual fit/VJP budget exceeded')
        s['actual_counts']=total
    def cold(self,c,item,earliest,identities):
        receipt=self.read(item['receipt']);launch=self.read(item['launch']);start=self.read(item['start'])
        identity=receipt['identity'];keys=('pid','create_time','executable','cmdline')
        require(all(k in identity and launch.get(k)==identity[k] and start.get(k)==identity[k] for k in keys),'Fresh cold START/LAUNCH/RECEIPT exact identity mismatch')
        key=canonical({k:identity[k] for k in keys});require(key not in identities,'Replayed cold process identity');identities.add(key)
        require(finite_number(identity['create_time']) and identity['create_time']>=earliest,'Cold predates all fit exits/pipeline admission')
        require(identity.get('source_sha256')==c['wrapper_sha256'] and identity.get('helper_sha256')==c['helper_sha256'],'Cold exact source/helper drift')
        require(receipt.get('target_free') is True and receipt.get('new_fit_calls')==0,'Cold must be actual target-free zero-fit reload')
        require(item['same_order_fresh_cold_exact'] is True,'Actual cold equality qualification absent')
        for field,ref in [('model_sha256','model'),('input_sha256','input'),('output_sha256','output')]:
            self.ref(item[ref]);require(receipt[field]==item[ref]['sha256'],'Cold bound '+ref+' mismatch')
        self.ref(item['expected']);require(item['expected']['sha256']==item['output']['sha256'],'Fresh cold output differs from persisted expected bytes')
        require('--cold' in identity['cmdline'] and receipt.get('attempt_id') and receipt['attempt_id'] in identity['cmdline'],'Fresh actual attempt argv required')
        return item['model']['sha256']
    def fit(self,c,s,item):
        fold=item['fold'];require(fold in c['folds'] and fold not in s['folds'],'Unexpected/duplicate fold; no fit retry')
        require(item['same_fold_parent_recipe_sha256']==c['parent_recipe_sha256'] and item['exact_control_recipe_sha256']==c['control_recipe_sha256'],'Same-fold parent/exact control identity required')
        require(item['support_ref']==c['fold_support_refs'][fold],'Exact fixed fold support/partition binding required');self.ref(item['support_ref'])
        require(item['outer_labels_decoded'] is False and item['official_feedback_used_for_fit'] is False and item['external_data_or_weights_used'] is False,'Fit data/feedback boundary')
        admitted=timestamp(s['stage_utc']['ADMITTED']).timestamp();finished=[]
        require(len(item['fit_workers'])==2,'Two actual finite arm workers required')
        for worker in item['fit_workers']:
            start=self.read(worker['start']);launch=self.read(worker['launch']);complete=self.read(worker['complete'])
            require(all(start.get(k)==launch.get(k) for k in ('pid','create_time','executable','cmdline')),'Fit exact START/LAUNCH identity mismatch')
            require(start['create_time']>=admitted and start['source_sha256']==c['wrapper_sha256'] and start['helper_sha256']==c['helper_sha256'],'Old fit/source cannot be adopted as new execution')
            require(complete.get('actual_fit_calls')==2 and complete.get('outer_labels_decoded') is False,'Both actual stages and outer boundary required')
            require(worker['exit_proven'] is True,'Both fit workers must actually exit before cold');finished.append(self.ref(worker['complete']).stat().st_mtime)
        total={k:0 for k in COUNTS};models=set();stage_ids=set()
        require(len(item['stages'])==4,'Four actual persisted selection/refit calls required')
        for stage in item['stages']:
            key=(stage['arm'],stage['stage']);require(key not in stage_ids and stage['arm'] in ('control','child') and stage['stage'] in ('selection','refit'),'Distinct two-arm/two-stage evidence');stage_ids.add(key)
            persisted=self.read(stage['persisted']);diagpath=self.ref(stage['diagnostics']);diag=json_read(diagpath)
            require(persisted['status']=='SUCCESSFUL_STAGE_PERSISTED' and persisted['stage']==stage['stage'],'Persist-first stage receipt required')
            files=persisted['file_sha256'];base=self.ref(stage['persisted']).parent
            names=('selected','selection_terminal') if stage['stage']=='selection' else ('refit','refit_terminal')
            needed={stage['stage']+tail for tail in ('_CURVES.json','_DIAGNOSTICS.json','_SETTINGS.json')}|{name+tail for name in names for tail in ('.pt','_INPUT.npz','_EXPECTED.npy')}
            require(needed.issubset(files),'Incomplete actual model/input/expected/curve persistence')
            for name,digest in files.items():
                p=(base/name).resolve();require(p.is_relative_to(base.resolve()) and p.is_file() and sha(p)==digest,'Persisted artifact drift')
            require(files[diagpath.name]==stage['diagnostics']['sha256'],'Diagnostics not bound to returned persisted stage')
            models.update(files[name+'.pt'] for name in names)
            counts=self.counters(c,diag)
            for k in COUNTS:total[k]+=counts[k]
        require(len(item['cold_states'])==8,'Eight actual fresh cold states per fold required')
        identities=set();coldmodels=[self.cold(c,v,max(finished),identities) for v in item['cold_states']]
        require(set(coldmodels)==models,'Cold states do not cover the persisted models')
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
        diagnostic=self.read(deployment['diagnostics']);require(diagnostic['fit_rows']==2754,'Full2754 current-V2 deployment fit required')
        self.ref(deployment['model']);counts=self.counters(c,diagnostic);self.add_counts(c,s,counts)
        require(deployment['outer_or_test_labels_decoded'] is False and deployment['official_feedback_used_for_fit'] is False,'Deployment no test/official target fit')
        identities=set();model=self.cold(c,deployment['cold'],timestamp(s['stage_utc']['TRANSFER_QUALIFIED']).timestamp(),identities)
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
        require(self.now()<timestamp(c['deadline_asia_shanghai']),'Package verified after hard user deadline')
        return dict(zip=item['zip'],csv_sha256=item['csv_sha256'],row_count=322,columns=rows[0],deployment_model=deployment['model'],deployment_cold_receipt=deployment['cold']['receipt'])
    def advance(self,experiment,stage,evidence_ref):
        lock=self.lock();c=s=None
        try:
            c,s=self.configuration(experiment);require(not s['stopped'],'STOP recipe is terminal; no automatic rescue')
            require(self.now()<timestamp(c['deadline_asia_shanghai']),'Hard user deadline expired')
            current=s['state'];require(stage in STAGES[1:],'Unknown transition')
            expected={'REVIEWED':'SOURCE_READY','ADMITTED':'REVIEWED','FIT_COMPLETE':'ADMITTED','TRANSFER_QUALIFIED':'FIT_COMPLETE','PACKAGE_VERIFIED':'TRANSFER_QUALIFIED'}[stage]
            require(current==expected or stage=='FIT_COMPLETE' and current=='FIT_COMPLETE','Out-of-order/incomplete transition')
            item=self.envelope(c,s,evidence_ref,stage)
            if stage=='REVIEWED':
                require(item['source_approved'] is True and item['runtime_approved'] is True and item['root_read_source_and_peer'] is True,'Actual independent source/runtime review and root read required')
                refs=[item['source_peer_review'],item['runtime_peer_review'],item['root_review']]
                require(len({v['path'] for v in refs})==3,'Independent/root evidence must be distinct')
                for ref in refs:self.read(ref)
            elif stage=='ADMITTED':
                resources=self.read(item['resource_observation']);require(item['maximum_total_counts']==c['maximum_total_counts'],'Admitted finite budget differs')
                require(resources['free_gib']>=5.9 and resources['free_gib']-resources['outstanding_reserved_gib']-1.4>=5.,'Measured RAM admission insufficient')
                require(resources['logical_cores']==22 and resources['busy_cores']+resources['pending_native_workers']+1<=20,'Measured total20/22 admission insufficient')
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
            if s['stage_utc'][stage] is None:s['stage_utc'][stage]=self.now().isoformat()
            self.event(s,stage,evidence=evidence_ref,actual_counts=dict(s['actual_counts']))
            if stage=='FIT_COMPLETE' and not s['folds'][item['fold']]['dual_comparator_pass']:
                self.stop(c,s,'NEGATIVE_FIXED_RECIPE_DUAL_COMPARATOR_FAILED',evidence_ref)
            else:
                s['candidate_created']=stage=='PACKAGE_VERIFIED';store(self.state_path(experiment),s)
            return s
        except Exception as error:
            if c is not None and s is not None:self.stop(c,s,type(error).__name__+': '+str(error),evidence_ref)
            raise
        finally:lock.unlink()
    def readiness(self,experiment):
        lock=self.lock()
        try:
            c,s=self.configuration(experiment);now=self.now();remaining=(timestamp(c['deadline_asia_shanghai'])-now).total_seconds()
            ready=s['state']=='PACKAGE_VERIFIED' and s['candidate_created'] and not s['stopped']
            reason='Verified actual fixed-recipe ZIP exists' if ready else s['stop_reason'] or 'Required actual transfer/package stages incomplete'
            if ready:
                try:self.ref(s['package']['zip'])
                except Exception as error:
                    self.stop(c,s,'Package artifact missing/drift after verification: '+str(error));ready=False;reason=s['stop_reason']
            status='READY_ZIP' if ready else 'NOT_READY'
            for minute in (10,5):
                name='T_MINUS_'+str(minute)+'_MINUTES'
                if remaining<=minute*60 and name not in s['deadline_checkpoints']:
                    receipt=dict(status=status,observed_utc=now.isoformat(),scheduled_asia_shanghai=(timestamp(c['deadline_asia_shanghai'])-timedelta(minutes=minute)).astimezone(TZ).isoformat(),seconds_remaining=remaining,late_observation_seconds=max(0.,minute*60-remaining),reason=reason,zip=s.get('package',{}).get('zip') if ready else None)
                    s['deadline_checkpoints'][name]=receipt;self.event(s,'DEADLINE_CHECKPOINT',name=name,status=status)
            durations={}
            for a,b in zip(STAGES,STAGES[1:]):
                durations[a+'_TO_'+b]=None if s['stage_utc'][a] is None or s['stage_utc'][b] is None else (timestamp(s['stage_utc'][b])-timestamp(s['stage_utc'][a])).total_seconds()
            out=dict(status=status,state=s['state'],stopped=s['stopped'],reason=reason,candidate_created=ready,zip=s.get('package',{}).get('zip') if ready else None,
              experiment_id=experiment,recipe_sha256=s['recipe_sha256'],deadline_asia_shanghai=c['deadline_asia_shanghai'],timezone='Asia/Shanghai',
              observed_utc=now.isoformat(),seconds_remaining=remaining,deadline_missed=remaining<0,deadline_checkpoints=s['deadline_checkpoints'],stage_utc=s['stage_utc'],stage_wall_seconds=durations,actual_counts=s['actual_counts'],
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
    report=dict(status='ACTUAL_PRIOR_FAILURE_METADATA_REPLAY_FAILCLOSED_PASS',replayed=rows,actual_fit_calls=0,numeric_imports=0,data_rows_decoded=0,model_loads=0,new_candidates=0,old_evidence_not_reclassified_new=True,completed_utc=utc_now().isoformat())
    store(Path(home or root/'release_pipeline')/'ACTUAL_FAILURE_REPLAY.json',report);return report

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('init');p.add_argument('--config',required=True)
    p=sub.add_parser('advance');p.add_argument('--experiment',required=True);p.add_argument('--stage',choices=STAGES[1:],required=True);p.add_argument('--receipt',required=True);p.add_argument('--sha256',required=True)
    p=sub.add_parser('readiness');p.add_argument('--experiment',required=True)
    sub.add_parser('replay-negative');args=ap.parse_args();pipe=Pipeline()
    if args.command=='init':result=pipe.initialize(json_read(args.config))
    elif args.command=='advance':result=pipe.advance(args.experiment,args.stage,dict(path=args.receipt,sha256=args.sha256))
    elif args.command=='readiness':result=pipe.readiness(args.experiment)
    else:result=replay_legacy_failures()
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
