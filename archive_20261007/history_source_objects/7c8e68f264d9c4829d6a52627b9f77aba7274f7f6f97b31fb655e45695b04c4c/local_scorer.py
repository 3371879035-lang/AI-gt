"""Local own-inner scorer. It cannot launch, train, or choose a checkpoint.

Every candidate point, source/data parent gate and same-FIT T2 proof is checked
before the first truth load. Only the prespecified 6000 endpoint is scored.
Local truth paths are kept outside the worker freeze/capsules.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import control_schema as s
from adaptation_controller import AdaptationController, compute_gate


class LocalTruthProvider:
    def __init__(self, bindings_ref, workspace, simulation_only):
        s.ref(bindings_ref, 'local metric metadata', True)
        self.bindings_ref = dict(bindings_ref)
        self.bindings = s.read_json(bindings_ref['path'])
        s.closed(self.bindings, {'schema','simulation_only','scopes'}, 'local metric bindings')
        s.require(self.bindings['schema']=='warm_adaptation_local_metric_bindings_v1'
            and self.bindings['simulation_only'] is simulation_only, 'Truth simulation mode binding')
        s.closed(self.bindings['scopes'], s.SCOPES, 'local own-inner metric scopes')
        self.workspace = Path(workspace).resolve()
        self.simulation_only = simulation_only
        self.loads = 0
        for scope,ref in self.bindings['scopes'].items():
            s.ref(ref, 'own-inner metric file', False)
            p = Path(ref['path']).resolve()
            s.require(p.is_relative_to(self.workspace) and p.name==scope+'.npz'
                and p.parent.name=='metric_only' and not Path(ref['path']).is_symlink(), 'Exact local metric-only own-inner path')
            lowered = str(p).lower()
            s.require(not any(token in lowered for token in ('original689','outer','testtruth','dream-rsi-2','ai+钢铁1','ai+钢铁2')),
                      'Forbidden truth or other-project path')

    def load(self, scope, ordered_ids_sha256):
        s.require(scope in s.SCOPES, 'Unknown metric scope')
        ref = self.bindings['scopes'][scope]
        s.ref(ref, 'authorized local truth', True)
        self.loads += 1
        with np.load(ref['path'],allow_pickle=False) as packet:
            s.require(set(packet.files)=={'query_ids','query_y'}, 'Exact own-inner truth packet')
            ids = packet['query_ids'].copy(); y = packet['query_y'].copy()
        validate_ids(ids, ordered_ids_sha256)
        s.require(y.dtype==np.float64 and y.shape==(len(ids),2)
            and np.isfinite(y).all() and (y>0).all(), 'Positive float64 own-inner two-target truth')
        return ids,y


def validate_ids(ids, expected_sha):
    s.require(ids.ndim==1 and len(ids)>0 and ids.dtype.kind in ('U','S','i','u')
              and len(set(map(str,ids.tolist())))==len(ids) and s.ids_sha(ids.tolist())==expected_sha, 'Exact ordered unique query IDs')


def prediction(ref, expected_ids):
    s.ref({k:ref[k] for k in ('path','sha256')}, 'prediction', True)
    with np.load(ref['path'],allow_pickle=False) as packet:
        s.require(set(packet.files)=={'query_ids','prediction'}, 'Exact query feature-only prediction schema')
        ids = packet['query_ids'].copy(); pred = packet['prediction'].copy()
    validate_ids(ids,expected_ids)
    s.require(pred.dtype==np.float64 and pred.shape==(len(ids),2)
              and np.isfinite(pred).all() and (pred>0).all(), 'Finite positive float64 physical prediction')
    return ids,pred


def _json(ref):
    s.ref(ref,'reference proof',True)
    return s.read_json(ref['path'])


def validate_references(controller, records):
    s.closed(records,s.SCOPES,'all three actual T2 references')
    validated = {}
    for scope,record in records.items():
        s.closed(record, {'prediction','source_result','saved_audit','root_reference_admission'}, 'T2 artifacts')
        frozen = controller.contract['T2_reference_bindings'][scope]
        for ref_key,binding_key in (('prediction','prediction_sha256'),('source_result','source_result_sha256'),
                ('saved_audit','saved_audit_sha256'),('root_reference_admission','root_reference_admission_sha256')):
            s.require(record[ref_key]['sha256']==frozen[binding_key], 'Frozen T2 reference changed '+ref_key)
        _json(record['source_result']); _json(record['saved_audit'])
        proof = _json(record['root_reference_admission'])
        # This is the admitted ancestor same-FIT reference, not E235 or an official score.
        legacy_binding = {k:v for k,v in frozen.items() if k!='root_reference_admission_sha256'}
        s.require(proof.get('schema')=='feature_actual_sameFIT_T2_reference_admission_v1'
            and proof.get('simulation_only')==controller.contract['simulation_only']
            and proof.get('scope')==scope and proof.get('reference_binding')==legacy_binding
            and proof.get('actual_same_FIT_T2') is True and proof.get('saved_source_recipe_ID_audit_passed') is True
            and s.hash64(proof.get('source_recipe_version_sha256')), 'Actual same-FIT T2 provenance')
        validated[scope] = prediction(record['prediction'],frozen['ordered_query_ids_sha256'])
    return validated


def metric(y,pred):
    w = np.abs(y-pred).sum(axis=0,dtype=np.float64)/np.abs(y).sum(axis=0,dtype=np.float64)
    s.require(np.isfinite(w).all(), 'Finite WMAPE')
    return {'Iron_WMAPE':float(w[0]),'Time_WMAPE':float(w[1]),'joint_score':float(100.0-50.0*w.sum())}


def score_completed_batch(controller, reference_records, truth_provider):
    s.require(controller.state['scoring_receipt'] is None, 'Already consumed this fixed batch score; no second truth read')
    s.require(truth_provider.loads==0, 'One complete batch scoring invocation per fresh local truth provider')
    s.require(truth_provider.simulation_only==controller.contract['simulation_only']
        and truth_provider.bindings_ref['sha256']==controller.contract['local_metric_bindings_sha256'], 'Frozen local truth metadata')
    inputs = controller.scoring_inputs()
    validated = []
    for item in inputs:
        audit = _json(item['saved_audit'])
        terminal = None
        # Read/validate every prediction before truth, including descriptive points.
        for point in audit['saved_points']:
            decoded = prediction(point['query_prediction'],item['intent']['scope_binding']['ordered_query_ids_sha256'])
            if point['step']==6000: terminal = decoded
        s.require(terminal is not None, 'Fixed primary prediction required')
        validated.append((item,terminal))
    references = validate_references(controller,reference_records)
    # Last byte/source recheck before truth. No partial audit opens this boundary.
    controller.scoring_inputs()
    truth = {scope:truth_provider.load(scope,controller.contract['scopes'][scope]['ordered_query_ids_sha256']) for scope in s.SCOPES}
    metrics = {}; baselines = {}
    for item,(ids,pred) in validated:
        tids,y = truth[item['intent']['scope']]
        s.require(np.array_equal(ids,tids) and pred.shape==y.shape, 'Candidate/query alignment')
        metrics[item['chain_id']] = metric(y,pred)
    for scope,(ids,pred) in references.items():
        tids,y = truth[scope]
        s.require(np.array_equal(ids,tids) and pred.shape==y.shape, 'Same-FIT T2/query alignment')
        baselines[scope] = metric(y,pred)
    return {'schema':'warm_adaptation_local_scoring_receipt_v1',
        'simulation_only':controller.contract['simulation_only'], 'contract_sha256':controller.contract_sha256,
        'study_binding':controller.contract['study_binding'],'primary_step':6000,
        'all_twelve_saved_audits_before_truth':True,'truth_loads':truth_provider.loads,
        'metrics':metrics,'T2_metrics':baselines,
        'worker_receipt_sha256s':{i['chain_id']:i['worker_receipt']['sha256'] for i in inputs},
        'saved_audit_sha256s':{i['chain_id']:i['saved_audit']['sha256'] for i in inputs},
        'reference_bindings':controller.contract['T2_reference_bindings'],
        'local_generator_sha256':s.file_sha(__file__),
        'metric_bindings_sha256':truth_provider.bindings_ref['sha256'],
        'gate':compute_gate(metrics,baselines)}


def main():
    p = argparse.ArgumentParser(description='All-12-audits-first local own-inner scorer; no training')
    p.add_argument('--contract',required=True);p.add_argument('--state',required=True)
    p.add_argument('--references',required=True);p.add_argument('--metric-bindings',required=True)
    p.add_argument('--metric-bindings-sha256',required=True);p.add_argument('--workspace',required=True)
    p.add_argument('--output',required=True)
    args = p.parse_args()
    output = Path(args.output);s.require(not output.exists(),'Retain prior scoring output')
    controller = AdaptationController(s.read_json(args.contract)).restore(s.read_json(args.state))
    provider = LocalTruthProvider({'path':args.metric_bindings,'sha256':args.metric_bindings_sha256},
                                 args.workspace,controller.contract['simulation_only'])
    receipt = score_completed_batch(controller,s.read_json(args.references),provider)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as stream:
        json.dump(receipt,stream,ensure_ascii=False,indent=2,allow_nan=False)


if __name__=='__main__': main()
