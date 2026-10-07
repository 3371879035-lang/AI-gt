"""Source-only next engineering handoff, no launch or admission authority."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
HERE=Path(__file__).resolve().parent
def ref(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
p=json.loads((HERE/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json').read_text(encoding='utf-8'))
g=json.loads((HERE/'CPU_ENGINEERING_GATE.json').read_text(encoding='utf-8'))
assert p['status']=='selected_CPU_primitive_gate_passed_no_research_training' and g['passed']
manifest=dict(schema='feature_contrastive_source_only_engineering_handoff_v1',at_utc=datetime.now(timezone.utc).isoformat(),
    proposal=ref(HERE/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'),
    CPU_gate=ref(HERE/'CPU_ENGINEERING_GATE.json'),
    source=[ref(HERE/n) for n in ('feature_model.py','stage_engine.py','check_feature_contract.py')],
    current=dict(source_primitives=True,synthetic_CPU_engineering_updates=76,math_gradient_calls=2,
        scientific_training_updates=0,CUDA_updates=0,real_packet_rows_loaded=0,query_truth_read=False,
        worker=False,controller=False,independent_freshprocess_checkpoint_audit=False,
        transfer=False,new_freeze=False,launch=False,scientific_score=None),
    completed_checks_count=len(g['checks']),
    exact_local_versions_from_actual_gate=g['software'],
    prerequisite_order=[
        'Root read final proposal, primary/homology and independent review; retain all earlier closed source/weights/control history.',
        'Create new pure assembler accepting only old authorized current fold feature/target FIT packet and feature-only query packet. Explicit exact fields, physical/resolved paths, packet bytes, ordered1468FIT/368query IDs must match existing actual T2 binding. Reject metric-only/querytruth files before tensor allocation.',
        'SSL child must load ONLY FIT feature file and IDs; hold FIT targets outside this stage. No stats/donor from query/test/outer/full2754. Head child separately admits FIT targets after complete fixed6000SSL boundary, or declared cold scratch/random no-SSL path.',
        'Native worker owns unique output creation; launcher stores own metadata separately. Bind process PID/create/exe/exactargv before claim, unknown identity fails closed. Do not restart active/complete children.',
        'Pin actual package versions, CPU thread and deterministic CUDA flags in new freeze and snapshots; software/device/thread changes reject resume before update. Primitives capture RNG but no production environment admission helper exists yet.',
        'Actual FIT-only engineering then necessary source-only CUDA capsule gate: small exact budget, explicit engineering ledger; no metric_only or querytruth remote. Prove equivalent init/complete optimizer+allRNG across terminal-resume and stage boundary.',
        'Independent freshprocess disk save/load/saved inference: no optimizer steps. Same declared inference partition must replay exactly, full weights/optimizer/RNG/stats/SSL boundary identities bind proof. Query grouping mathematical/numerical tolerance separately declared; no arbitrary-BLAS-shape bitexact claim.',
        'Add label-free SSL diagnostic traces: encoder/projection gradient groups, embedding norms/component variance, diagonal versus off-diagonal cosine, effective value corruption/constant/category counts and identical positive actual IDs. Report false-negative/nuisance limitations. Diagnostics are not WMAPE or model gains.',
        'Controller must implement distinct SSL/head clock and admit fixed primary head6000, not all20000 merely because primitive ceiling permits it. Count SSL and head actual updates/backward separately; unknown quality stays null.',
        'Reuse actual sameFIT T2/Mini only in the local scorer after all savedpoint/source/schema/IDs/hash gates. Stage pretraining has no own-inner metric access. Consume actual completed feedback once, not saved-file presence or simulations. Cost feedback must include audited availability timing plus stage costs.',
        'Independent new freeze bound to rootclosed2c8907, final proposal and positive engineering gates BEFORE research launch. Only after all12 primary audited heads and fixed local gate may the model-led policy admit matched quartet terminal continuation. No hypothesis scores or predicted improvement inserted.',
        'After positive development gate, independently freeze a prospective confirmation recipe with legal new FIT packet and matching rebuilt T2 before sealed truth. That future scope is not authorized by the current primitive interface.'
    ],
    diagnostic_export_separate='ONE requested diagnostic Mini export remains owned by cold_source_static_guard, independently gated/frozen. No automatic competition upload by this proposal.',
    history_preserved='Current mutable metadata remains rootclosed102000; no new phase active/running flag is set by this source handoff.')
out=HERE/'ENGINEERING_HANDOFF.json'
out.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(ref(out),ensure_ascii=False))
