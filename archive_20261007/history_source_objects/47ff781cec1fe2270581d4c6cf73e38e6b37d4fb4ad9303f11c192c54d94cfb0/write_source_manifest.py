"""Nontraining source/proposal and prior byte-exact resource gate manifest."""
from pathlib import Path
import hashlib,json
from adapter import configs
from prepare import sha,read,write,SOURCE_NAMES
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'context_association_risk_v1'
receipt=OLD/'RESOURCE_TESTS.json';z=read(receipt)
if z['helper_sha256']!=sha(ROOT/'resource_gate.py'):raise ValueError('Shared tested helper source mismatch')
write(ROOT/'RESOURCE_TESTS_REUSE.json',dict(passed=z['status']=='passed' and z['check_count']==6 and all(c['passed'] for c in z['checks']),
    original_receipt=str(receipt),original_receipt_sha256=sha(receipt),helper_sha256=sha(ROOT/'resource_gate.py'),prior_engineering_checks_reused_byte_exact=6,
    source_changed=False,new_concurrency_tests_claimed=False,new_process_started=False,production_lock_touched=False))
old=read(OLD/'SESSION.json')
write(ROOT/'GRAMMAR.json',dict(new_configs=configs(),seed=20261003,historical=old['historical_source_refs'],
    prior_same_fold_control_summary=old['historical_same_fold_own_inner_controls'],actual_new_chains=18,old_chain_optimizer_training_repeated=False,
    all_lawful_FIT_support=True,same_spout_support_filter=False,source_kind='Independent feature-only geometry and literal target aggregation',
    policy_selection_file='HISTORY_POLICY_SELECTION.json',policy_selection_sha256=sha(ROOT/'HISTORY_POLICY_SELECTION.json')))
write(ROOT/'PROPOSAL.json',dict(schema='literal_geometry_RNC_origin_proposal_v1',implementation='Prepared source, not frozen or long training',
    mechanism='Learn label-free FIT feature metric; literal all-lawful-FIT kernel values enforce an explicit support-label prediction path.',
    causal_risk_pair='Same encoder allocation/init/seed/episode budget; literal-MAE versus one-view rank-neighborhood contrastive FIT objective; no mixed auxiliary loss.',
    origins=['Time lawfulOOF residual outputoffset','raw22 absolute Time independent, only oldIron retained at decode','raw22 direct dual independent Iron and Time'],
    primary_sources=['https://arxiv.org/abs/2210.01189','https://github.com/kaiwenzha/Rank-N-Contrast'],
    adaptation='One view, no external augmentation/pretraining; temperature2; literal distance-softmax value aggregation. Same risk pair independent output spaces. Author RNC geometric target and kernel estimator are distinct objectives.',
    homology='Earlier TabR/retrieval/kernel heads and RFM exist; new feature-only rank geometry plus literal value path is a causal new combination, no full-history-first or full TabPFN claim.',
    pre_freeze_concretization='Initial same-spout proposal was replaced before any long freeze by all-lawful-FIT memory; real category remains an input token. No adaptive category filtering.',
    FIT_roles='Episode support/query disjoint actual IDs; joint encode features once; FIT metric excludes whole query chunk from support. Heldout query uses all lawful FIT support and has no target in worker.',
    parameter_and_state='AdamW .001/weight_decay .0001/clip2; latest model plus optimizer, NumPy and Torch RNG, all source/data/config/seed identity bound. No seed/width/temperature sweep.',
    validation='Development folds reused. External own-inner metric selects only actual completed checkpoints; separate later fixed label-blind outer confirmation required; original689 and official never rewards.',
    limitations=['Episode96 to fullFIT support size changes metric bandwidth/density; explicitly diagnosed, no end-to-end honesty claim.',
        'RNC geometry quality does not guarantee MAE/WMAPE improvement; objectives and decoder differ.',
        'Deep observation8192/cap32768 are finite resources, not adequate-training proof.',
        'Historical99 checkpoint replay ties static terminal score and cost; runtime rule bound, no policy uplift.',
        'Row bootstrap intervals use reused correlated development observations, not independent retraining or calibrated noise floor.'],
    evidence=dict(model_tests=15,actual_short_gates=18,engine_protocol_checks=20,policy_checks=20,
        actual_gate_sha256=sha(ROOT/'engineering_actual_gate/ACTUAL_FIT_GATE.json'),metadata_amendment_sha256=sha(ROOT/'engineering_actual_gate/METADATA_GATE_AMENDMENT.json'),
        ENGINE_TESTS_sha256=sha(ROOT/'ENGINE_TESTS.json'),policy_selection_sha256=sha(ROOT/'HISTORY_POLICY_SELECTION.json')),
    source_manifest={n:sha(ROOT/n) for n in SOURCE_NAMES},long_research_started=False,source_frozen=False))
print(json.dumps(dict(source_ready=True,long_training_started=False,source_count=len(SOURCE_NAMES)),ensure_ascii=False))
