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
    jobs=[]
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
            p=ROOT/'jobs'/(jid+'.json')
            if not p.exists():put(p,job)
            else:assert json.loads(p.read_text('utf-8'))['source_hash']==digest
            jobs.append(jid)
    graph_path=ROOT/'RESEARCH_GRAPH.json';graph=json.loads(graph_path.read_text('utf-8')) if graph_path.exists() else []
    seen={x['experiment_id'] for x in graph}
    for c in candidates:
        if c['experiment_id'] not in seen:graph.append({**c,'stage':stage,'source_hash':digest,'proposal':str(proposal_path),
            'research_parent':c.get('research_parent','historical_structural_diagnosis')})
    put(graph_path,graph)
    print(json.dumps(dict(batch=batch,source_hash=digest,queued=jobs),ensure_ascii=False))

def main(batch):
    if batch=='mechanism':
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
    else:raise ValueError(batch)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('batch',choices=['mechanism','history','pressure_child','separate_child']);main(p.parse_args().batch)
