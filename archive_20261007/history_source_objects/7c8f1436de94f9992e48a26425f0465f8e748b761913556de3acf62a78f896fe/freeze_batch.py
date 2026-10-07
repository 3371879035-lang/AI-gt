"""Freeze explicit causal mechanisms into independent immutable experiments."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n','utf-8')

def freeze(candidates, files, batch, stage='pilot'):
    origins={'experiment_worker.py':ROOT/'worker_template.py',**files}
    hashes={n:sha(p) for n,p in origins.items()}
    digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    snapshot=ROOT/'snapshots'/digest[:20];snapshot.mkdir(exist_ok=True)
    for name,p in origins.items():
        dst=snapshot/name
        if not dst.exists():shutil.copyfile(p,dst)
        assert sha(dst)==hashes[name]
    proposal=dict(batch=batch,created_at=datetime.now(timezone.utc).isoformat(),source_hash=digest,
        candidates=candidates,stage=stage,origin='Codex designs code and causal controls from historical evidence',
        official_scores_used_for_fitting_reward=False,not_full_paper_reproduction=True,
        research_parent='historical failure diagnosis; no invented predecessor model checkpoint')
    proposal_path=ROOT/'proposals'/(batch+'.json')
    if not proposal_path.exists():put(proposal_path,proposal)
    feedback=ROOT/'RESEARCH_PLAN.json';feedback_hash=sha(feedback)
    archive=ROOT/'feedback_snapshots'/(feedback_hash+'.json');archive.parent.mkdir(exist_ok=True)
    if not archive.exists():shutil.copyfile(feedback,archive)
    jobs=[];new_jobs=[]
    for fold_index,fold in enumerate(('dev0','dev1')):
        pd=ROOT/'data/parents_w07'/fold;meta=json.loads((pd/'metadata.json').read_text('utf-8'))
        for i,c in enumerate(candidates):
            jid=c['experiment_id']+'_'+fold
            recipe=hashlib.sha256(json.dumps(dict(source=digest,module=c['module'],config=c['config']),sort_keys=True).encode()).hexdigest()
            job=dict(job_id=jid,experiment_id=c['experiment_id'],module=c['module'],config=c['config'],
                root=str(ROOT),fold=fold,seed=261003,order=fold_index*1000+c.get('order',i),
                source_directory=str(snapshot),source_files=hashes,source_hash=digest,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(pd/'predictions.npz'),
                parent_metadata_sha256=sha(pd/'metadata.json'),proposal_sha256=sha(proposal_path),
                feedback_sha256=feedback_hash,created_at=datetime.now(timezone.utc).isoformat(),
                family=c['family'],stage=stage,recipe_hash=recipe,estimated_seconds=c.get('estimated_seconds',600),
                exact_control=c.get('exact_control'),research_parent=c.get('research_parent','historical_structural_diagnosis'))
            if c.get('requires_warm_experts'):
                manifest=ROOT/'data/warm_experts'/fold/'manifest.json'
                warm=json.loads(manifest.read_text('utf-8'))
                for stage_name in ('selection','refit'):
                    # Full19 uses the verified 13-member manifest for exact
                    # stage partitions, then expands via its frozen binding.
                    if len(warm[stage_name]['entries'])!=c['config'].get('required_expert_count',13):
                        raise ValueError('Stored expert subset cardinality differs')
                job.update(requires_warm_experts=True,warm_manifest_sha256=sha(manifest))
            p=ROOT/'jobs'/(jid+'.json')
            if not p.exists():
                put(p,job);new_jobs.append(jid)
            else:
                existing=json.loads(p.read_text('utf-8'))
                assert existing['source_hash']==digest and existing['recipe_hash']==recipe
            jobs.append(jid)
    graph_path=ROOT/'RESEARCH_GRAPH.json';graph=json.loads(graph_path.read_text('utf-8')) if graph_path.exists() else []
    seen={x['experiment_id'] for x in graph}
    for c in candidates:
        if c['experiment_id'] not in seen:graph.append({**c,'stage':stage,'source_hash':digest,'proposal':str(proposal_path),
            'research_parent':c.get('research_parent','historical_structural_diagnosis')})
    put(graph_path,graph)
    print(json.dumps(dict(batch=batch,source_hash=digest,jobs=jobs,new_jobs=new_jobs),ensure_ascii=False))

def main(batch):
    if batch=='independent_dataaware':
        d=ROOT/'line_mechanism/independent_dataaware'
        r=json.loads((d/'READY_FOR_ROOT_REVIEW.json').read_text('utf-8'))
        gate=json.loads((ROOT/'reviews/B13_DATAAWARE_ROOT_ENGINEERING_REVIEW.json').read_text('utf-8'))
        assert gate['status']=='ROOT_APPROVED_FIXED_BUDGET_INDEPENDENT_GRAPH_NOT_YET_FROZEN'
        assert gate['ready_sha256']==sha(d/'READY_FOR_ROOT_REVIEW.json') and gate['module_sha256']==sha(d/r['module'])
        assert gate['independent_source_review']['blocking_findings']==0
        for n,h in r['source_files'].items():assert sha(d/n)==h
        assert sha(d/'worker_template.py')==sha(ROOT/'worker_template.py')
        for key in ('history','tests','actual_worker_smoke'):
            assert sha(r[key]['path'])==r[key]['sha256']
        candidates=[{**c,'order':1200+i,'research_parent':'Historical completed15 TD-S controls and fit-memorization diagnosis; B12 teacher-world branch learning is retired',
            'causal_change':'Independent target-native complete functions with learned numerical maps, activation adaptivity and scheduled regularizers. Identical full graph/capacity/clock with neutral versus fit-X unitvariance/he+5 dense initialization; no parent predictions.'} for i,c in enumerate(r['proposed_configs'])]
        assert len(candidates)==2 and all(c['config']['max_epochs']==256 and not c['requires_warm_experts'] for c in candidates)
        settings=json.loads((ROOT/'SETTINGS.json').read_text('utf-8'))
        assert settings['worker_memory_estimates_gb'].get(r['module'])==1.4
        freeze(candidates,{r['module']:d/r['module']},'B13_independent_dataaware_complete','structural_child')
    elif batch=='teacher_world':
        d=ROOT/'line_parent_audit/honest_information/teacher_world'
        r=json.loads((d/'TEACHER_WORLD_ENGINEERING_REPORT.json').read_text('utf-8'))
        gate=json.loads((ROOT/'reviews/B12_TEACHER_WORLD_ROOT_ENGINEERING_REVIEW.json').read_text('utf-8'))
        assert gate['status']=='ROOT_APPROVED_SINGLE_FIXED_BUDGET_CAUSAL_PILOT_NOT_YET_FROZEN'
        assert gate['engineering_report_sha256']==sha(d/'TEACHER_WORLD_ENGINEERING_REPORT.json')
        assert gate['source_sha256']==sha(d/'world_decoder.py')
        for name,h in r['source_hashes'].items():assert sha(d/name)==h
        assert sha(d/'worker_template.py')==sha(ROOT/'worker_template.py')
        assert sha(d/'world_bindings.json')==r['world_bindings_sha256']
        assert len(r['smokes'])==4 and all(s['cold_bitwise_equal'] for s in r['smokes'])
        assert all(not s['curves']['outer_labels_used_for_selection'] for s in r['smokes'])
        components=json.loads((d/'component_hashes.json').read_text('utf-8'))
        assert len(components)==4
        for name,h in components.items():assert sha(d/name)==h
        arms=[('WORLD_I0_FrozenTeacherCommittee','frozen_world'),('WORLD_I1_SharedBranchTeacherServing','learned_world')]
        candidates=[dict(experiment_id=eid,module='world_decoder.py',config=dict(arm=arm,max_epochs=20,patience=5,penalty_weight=.0003),
            family='complete_teacher_world_serving_boundary',requires_warm_experts=True,
            exact_control=None if i==0 else arms[0][0],research_parent='PAIR_H2_OOFBranch',
            order=1100+i,estimated_seconds=180,
            causal_change='Shared798-parameter19 branch-log learner recomposes each actual row-excluding teacher world before physical averaging; epoch0 actual committee, full W07 separately matched. Serving-size intervention, not fresh holdout or pure self-inclusion cause.') for i,(eid,arm) in enumerate(arms)]
        names=('world_decoder.py','paired_decoder.py','full19_decoder.py','common_exp_decoder.py',
               'fit_metric_update.py','model_common.py','bindings.json','world_bindings.json','component_hashes.json')
        files={n:d/n for n in names};files.update({n:d/n for n in components})
        freeze(candidates,files,'B12_complete_teacher_world_serving','structural_child')
    elif batch=='paired_branch':
        d=ROOT/'line_parent_audit/honest_information/paired_branch'
        r=json.loads((d/'PAIRED_CAUSAL_ENGINEERING_REPORT.json').read_text('utf-8'))
        assert r['status']=='PAIRED_CAUSAL_ENGINEERING_PASS_NOT_FROZEN_OR_FORMALLY_QUEUED'
        for name,h in r['source_hashes'].items():assert sha(d/name)==h
        assert sha(d/'worker_template.py')==sha(ROOT/'worker_template.py')
        assert len(r['smokes'])==6 and all(s['cold_bitwise_equal'] for s in r['smokes'])
        assert {(s['fold'],s['arm']) for s in r['smokes']}=={(f,a) for f in ('dev0','dev1') for a in ('frozen','in_fit','oof')}
        assert set(r['negative_scope_tests'])=={'overlap','fit_order','query_order'}
        assert {'reject_changed_source_hash','reject_changed_path_hash'}<=set(r['integrity_rejection_tests'])
        assert sha(r['teacher_trace_proof_path'])==r['teacher_trace_proof_sha256']
        for entry in r['history_source_hashes']:assert sha(entry['path'])==entry['sha256']
        components=json.loads((d/'component_hashes.json').read_text('utf-8'))
        assert len(components)==4 and components==r['component_hashes']
        for name,h in components.items():assert sha(d/name)==h
        for s in r['smokes']:
            assert not s['curves']['outer_labels_used_for_selection']
            if s['arm']=='frozen':assert abs(s['bounded_local_delta_only'])<1e-8 and s['epochs']==0
            for stage in ('selection','refit'):
                assert s['curves'][stage][0]['epoch']==0
                for row in s['curves'][stage][1:]:
                    u=row['update'];assert u['raw_fit_after']<=u['raw_fit_before']+1e-13
        arms=[('PAIR_H0_FrozenW07','frozen'),('PAIR_H1_InFitBranch','in_fit'),('PAIR_H2_OOFBranch','oof')]
        candidates=[dict(experiment_id=eid,module='paired_decoder.py',config=dict(arm=arm),
            family='semantic_branch_supervision_boundary',requires_warm_experts=True,
            exact_control=None if i==0 else arms[i-1][0],research_parent='FULL_G2_CrossCovariance',
            order=1000+i,estimated_seconds=180,
            causal_change='Same raw22/log19 design and798 parameters; original19 branch-log shifts with actual baseline; in-fit versus row-excluding OOF supervised components, same full-current-fit serving. Joint teacher-size/self-inclusion boundary, not hidden-neuron alignment or generic new19 OOF gating.') for i,(eid,arm) in enumerate(arms)]
        names=('paired_decoder.py','full19_decoder.py','common_exp_decoder.py','fit_metric_update.py',
               'model_common.py','bindings.json','component_hashes.json')
        files={n:d/n for n in names}
        files.update({n:d/n for n in components})
        freeze(candidates,files,'B11_paired_semantic_branch','structural_child')
    elif batch=='full19_covariance':
        d=ROOT/'line_parent_audit/full19';r=json.loads((d/'FULL19_ENGINEERING_REPORT.json').read_text('utf-8'))
        assert r['status']=='ENGINEERING_PASS_PENDING_ROOT_REVIEW_NOT_FORMAL_QUEUE'
        for name,h in r['source_hashes'].items():assert sha(d/name)==h
        assert sha(d/'worker_template.py')==sha(ROOT/'worker_template.py')
        assert len(r['tests'])==4 and sum(t['query_rows'] for t in r['tests'])==1929
        assert all(t['member_count']==19 and t['parent_independent'] and t['changed_X_changes_prediction'] for t in r['tests'])
        assert all(max(t['max_absolute_delta_by_target'])<1e-3 and t['cold_load_max_abs']<=1e-8 for t in r['tests'])
        assert set(r['negative_scope_checks'])=={'overlap','changed_query_order','changed_fit_order'}
        assert r['numerical_metric_tests']['passed']==r['numerical_metric_tests']['run']==4
        assert len(r['trained_cold_load_tests'])==3 and all(t['cold_bitwise_equal'] for t in r['trained_cold_load_tests'])
        assert {s['arm'] for s in r['worker_bounded_smokes']}=={'frozen_function','block_diagonal','cross_hidden'}
        for s in r['worker_bounded_smokes']:
            for stage in ('selection','refit'):
                for row in s['curves'][stage]:
                    u=row.get('update')
                    if u and u.get('accepted'):assert u['raw_fit_after']<=u['raw_fit_before']+1e-13 and u['actual_parameter_movement_L2']>0
        arms=[('FULL_G0_FrozenW07','frozen_function'),('FULL_G1_BlockCovariance','block_diagonal'),('FULL_G2_CrossCovariance','cross_hidden')]
        candidates=[dict(experiment_id=eid,module='full19_decoder.py',config=dict(arm=arm),
            family='full_parent_function_covariance_decoder',requires_warm_experts=True,
            exact_control=None if i==0 else arms[i-1][0],research_parent='EXP_F2_CrossHidden',
            order=900+i,estimated_seconds=180,
            causal_change='Restore actual complete19 W07 function and original role coefficients; full fit covariance direction plus actual raw-risk acceptance; fixed real X baseline and original heads migrated to full common hidden decoder. Three connectivity controls; 13 warm manifest used only for verified stage partitions.') for i,(eid,arm) in enumerate(arms)]
        files={n:d/n for n in ('full19_decoder.py','common_exp_decoder.py','fit_metric_update.py','model_common.py','bindings.json')}
        freeze(candidates,files,'B10_full19_covariance','structural_child')
    elif batch=='mechanism':
        d=ROOT/'line_mechanism';m=json.loads((d/'FROZEN_PROPOSALS.json').read_text('utf-8'))
        for n,h in m['source_files'].items():assert sha(d/n)==h
        freeze(m['candidates'],{n:d/n for n in m['source_files']},'B01_mechanism')
    elif batch=='history':
        d=ROOT/'line_history'
        arms=[('HIST_A0_AdditivePhysical','surface','additive','empirical_orthogonal_hierarchical_surface','HIST_A1_OrthogonalOpen'),
              ('HIST_A1_OrthogonalOpen','surface','orthogonal_open','empirical_orthogonal_hierarchical_surface','HIST_A0_AdditivePhysical'),
              ('HIST_A2_OrthogonalHierarchical','surface','orthogonal_gate','empirical_orthogonal_hierarchical_surface','HIST_A1_OrthogonalOpen'),
              ('HIST_B0_FixedMetricAffine','metric_local','fixed_affine','differentiable_metric_local_affine','HIST_B2_LearnedMetricAffine'),
              ('HIST_B1_LearnedMetricConstant','metric_local','learned_constant','differentiable_metric_local_affine','HIST_B2_LearnedMetricAffine'),
              ('HIST_B2_LearnedMetricAffine','metric_local','learned_affine','differentiable_metric_local_affine','HIST_B0_FixedMetricAffine')]
        candidates=[]
        for i,(eid,line,arm,family,control) in enumerate(arms):
            cfg=dict(line=line,max_epochs=160 if line=='surface' else 80)
            cfg['surface_arm' if line=='surface' else 'metric_arm']=arm
            if line=='metric_local':cfg['memory_fraction']=1.0
            candidates.append(dict(experiment_id=eid,module='history_models.py',config=cfg,family=family,
                exact_control=control,order=100+i,estimated_seconds=500 if line=='surface' else 1000))
        freeze(candidates,{'history_models.py':d/'history_models.py'},'B02_history')
    elif batch=='pressure_child':
        d=ROOT/'line_history/child';report=json.loads((d/'CHILD_TEST_REPORT.json').read_text('utf-8'))
        assert report['status']=='PASS' and sha(d/'pressure_lad_child.py')==report['source_sha256']
        arms=[('HIST_C0_ConvexPhysicalAllFields','solver_control'),
              ('HIST_C1_TargetSchemaRawPressure','schema_control'),
              ('HIST_C2_TargetSchemaPressureCoordinates','pressure_child')]
        candidates=[dict(experiment_id=eid,module='pressure_lad_child.py',config=dict(arm=arm),
            family='empirical_orthogonal_hierarchical_surface',stage='structural_child',
            exact_control=arms[max(0,i-1)][0],order=200+i,estimated_seconds=180,
            research_parent='HIST_A2_OrthogonalHierarchical',
            causal_change='Independent convex physical-target LAD with targetwise selection; schema/pressure controls separate solver and representation') for i,(eid,arm) in enumerate(arms)]
        freeze(candidates,{'pressure_lad_child.py':d/'pressure_lad_child.py'},'B03_convex_pressure_child','structural_child')
    elif batch=='separate_child':
        d=ROOT/'line_mechanism';m=json.loads((d/'FROZEN_CHILD_PROPOSALS.json').read_text('utf-8'))
        assert m['tests']['passed']==m['tests']['run'] and not m['tests']['failures']
        for n,h in m['source_files'].items():assert sha(d/n)==h
        candidates=[{**c,'research_parent':'MECH_B1_LocalAffineTrueDifference',
                     'order':300+i,'estimated_seconds':120} for i,c in enumerate(m['candidates'])]
        freeze(candidates,{n:d/n for n in m['source_files']},'B04_target_separable_child','structural_child')
    elif batch=='warm_function':
        d=ROOT/'line_history/next';report=json.loads((d/'NEXT_TEST_REPORT.json').read_text('utf-8'))
        assert report['status']=='PASS' and sha(d/'warm_full_function.py')==report['source_sha256']
        smoke=json.loads((d/'LIVE_TRAINING_SMOKE.json').read_text('utf-8'))
        assert smoke['status']=='PASS' and smoke['source_sha256']==report['source_sha256']
        arms=[('WARM_D0_FrozenSubsetFunction','frozen_function',None),
              ('WARM_D1_JointBodyControl','body_control','WARM_D0_FrozenSubsetFunction'),
              ('WARM_D2_HiddenMessages','message_time','WARM_D1_JointBodyControl'),
              ('WARM_D3_DetachedIronAuxiliary','message_aux_detached','WARM_D2_HiddenMessages'),
              ('WARM_D4_JointIronSupervision','message_joint','WARM_D3_DetachedIronAuxiliary')]
        candidates=[dict(experiment_id=eid,module='warm_full_function.py',
            config=dict(arm=arm,required_expert_count=13,max_epochs=60),
            family='warm_hidden_full_function',requires_warm_experts=True,exact_control=control,
            research_parent='historical fold-trained 13-Time-expert subset; reviewed member_objective and frozen hidden readout implementations',
            causal_change='Complete subset Time function with hidden messages before median scalar compression; original median heads retained, no parent Time delta, matching Iron retained',
            order=400+i,estimated_seconds=600) for i,(eid,arm,control) in enumerate(arms)]
        freeze(candidates,{'warm_full_function.py':d/'warm_full_function.py',
            'model_common.py':d/'model_common.py'},'B05_warm_hidden_full_function')
    elif batch=='common_decoder':
        d=ROOT/'line_history/decoder'
        m=json.loads((d/'FROZEN_DECODER_PROPOSALS.json').read_text('utf-8'))
        assert m['tests']['status']=='PASS' and m['live_smoke']['status']=='PASS'
        for name,digest in m['source_files'].items():
            assert sha(d/name)==digest
        for c in m['candidates']:
            assert c['requires_warm_experts'] and c['config']['required_expert_count']==13
        freeze(m['candidates'],{n:d/n for n in m['source_files']},
            'B06_common_hidden_decoder','structural_child')
    elif batch=='clamped_rate':
        d=ROOT/'line_mechanism/depth2'
        m=json.loads((d/'FROZEN_DEPTH2_PROPOSALS.json').read_text('utf-8'))
        assert m['tests']['passed']==m['tests']['run'] and not m['tests']['failures'] and not m['tests']['errors']
        smoke=json.loads((d/'LIVE_TRAINING_SMOKE.json').read_text('utf-8'))
        assert smoke['status']=='PASS'
        for name,digest in m['source_files'].items():
            assert sha(d/name)==digest and smoke['source_files'][name]==digest
        candidates=[{**c,'requires_warm_experts':True,
            'research_parent':'WARM_D4_JointIronSupervision fit-only gradient diagnosis',
            'order':500+c.get('dispatch_priority',0),
            'estimated_seconds':300,
            'causal_change':'Prelearn label-clamped input-only rate, freeze nuisance before full Time training; optional exact AdamW proposal direction guard'} for c in m['candidates']]
        freeze(candidates,{n:d/n for n in m['source_files']},
            'B07_staged_clamped_rate_supervision','structural_child')
    elif batch=='common_exp':
        d=ROOT/'line_history/common_exp'
        m=json.loads((d/'FROZEN_COMMON_EXP_PROPOSALS.json').read_text('utf-8'))
        for key in ('tests','live_smoke','fit_only_diagnostic','history_coverage'):
            gate=m[key];assert sha(d/gate['report'])==gate['report_sha256']
            report=json.loads((d/gate['report']).read_text('utf-8'))
            assert report['status'].startswith('PASS')
        assert m['tests']['passed']==m['tests']['run']
        smoke=json.loads((d/m['live_smoke']['report']).read_text('utf-8'))
        assert smoke['cold_process_bitwise_reload'] and smoke['actual_worker_learning_calls']
        assert sha(Path(m['rejected_parent_review']['path']))==m['rejected_parent_review']['sha256']
        for name,digest in m['source_files'].items():
            assert sha(d/name)==digest and smoke['source_files'][name]==digest
        candidates=[{**c,'order':600+i} for i,c in enumerate(m['candidates'])]
        freeze(candidates,{n:d/n for n in m['source_files']},
            'B08_function_preserving_common_exp_decoder','structural_child')
    elif batch=='hidden_innovation':
        d=ROOT/'line_mechanism/depth3'
        m=json.loads((d/'FROZEN_DEPTH3_PROPOSALS.json').read_text('utf-8'))
        assert m['tests']['passed']==m['tests']['run'] and not m['tests']['failures'] and not m['tests']['errors']
        assert sha(Path(m['review_path']))==m['review_sha256']
        assert sha(d/'LIVE_TRAINING_SMOKE.json')==m['smoke_sha256']
        smoke=json.loads((d/'LIVE_TRAINING_SMOKE.json').read_text('utf-8'))
        assert smoke['status']=='PASS' and smoke['used_actual_worker_learning_calls']
        assert smoke['cold_load']['status']=='PASS' and smoke['epoch0_fallback_legal']
        assert smoke['detached_and_Time_only_deployed_predictions_bitwise_identical']
        assert sha(ROOT/'worker_template.py')==smoke['worker_sha256']
        for name,digest in m['source_files'].items():
            assert sha(d/name)==digest and smoke['source_files'][name]==digest
        candidates=[{**c,'requires_warm_experts':True,
            'research_parent':'B07 staged frozen-rate product supervision target-mismatch diagnosis',
            'order':700+c.get('dispatch_priority',0),'estimated_seconds':150,
            'causal_change':'Independent signed auxiliary decoder learns legal OOF Iron innovations from actual post-message hidden; product Time pseudolabel removed; detached and direct-label controls'} for c in m['candidates']]
        freeze(candidates,{n:d/n for n in m['source_files']},
            'B09_warm_hidden_innovation_supervision','structural_child')
    else:raise ValueError(batch)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('batch',choices=['mechanism','history','pressure_child','separate_child','warm_function','common_decoder','clamped_rate','common_exp','hidden_innovation','full19_covariance','paired_branch','teacher_world','independent_dataaware']);main(p.parse_args().batch)
