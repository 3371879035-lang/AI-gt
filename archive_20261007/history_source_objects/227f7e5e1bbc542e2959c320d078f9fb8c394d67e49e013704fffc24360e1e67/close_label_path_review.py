"""Interpret completed aggregate FIT-only diagnostics, never open any data packet."""
import hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(n,x):(P/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
d=json.loads((P/'LABEL_PATH_DIAGNOSTIC.json').read_text(encoding='utf-8'))
summary=[]
for m in d['models']:
    panels=m['two_diagnostic_FIT_panels']
    def bounds(name):return [min(p[name] for p in panels),max(p[name] for p in panels)]
    summary.append(dict(fold=m['fold'],role=m['role'],step=m['step'],
        support_label_SD_normalized=bounds('support_label_sd'),
        permuted_label_response_Time_RMS=bounds('permuted_output_difference_Time_units'),
        normalized_output_SD=bounds('correct_prediction_std'),
        label_Jacobian_row_L1_range=[min(p['label_Jacobian']['mean_row_L1'] for p in panels),max(p['label_Jacobian']['mean_row_L1'] for p in panels)],
        query_feature_Jacobian_row_L1_range=[min(p['FIT_scaled_query_input_Jacobian']['mean_row_L1'] for p in panels),max(p['FIT_scaled_query_input_Jacobian']['mean_row_L1'] for p in panels)],
        label_Jacobian_dominant_singular_energy_range=[min(p['label_Jacobian']['dominant_singular_energy_fraction'] for p in panels),max(p['label_Jacobian']['dominant_singular_energy_fraction'] for p in panels)]))
write('LABEL_PATH_INTERPRETATION.json',dict(schema='read_only_sameFIT_label_path_interpretation_v1',
    diagnostic_sha256=sha(P/'LABEL_PATH_DIAGNOSTIC.json'),source_review_sha256=sha(P/'LABEL_PATH_SOURCE_REVIEW.json'),
    homology_sha256=sha(P/'LABEL_FORCED_HOMOLOGY.json'),models=summary,
    measured_findings=[
        'All best/latest models match frozen source/data/model hashes and memory contains only actual own FIT rows.',
        'Support labels do enter embeddings; permutation changes both embedding states at roughly 0.035 to 0.042 normalized hidden RMS.',
        'Selected output changes after permuting support labels are negligible on these two FIT-only panels per model.',
        'Selected label Jacobians are almost rank one; most influence is spread over many support rows rather than row-specific label alignment.',
        'dev1/dev2 endpoints are nearly constant corrections and also have negligible query-feature Jacobians; both feature and label response collapse.',
        'The attention query-readout and final normalization/readout jointly shrink label permutation differences. This locates attenuation along the actual path but does not isolate a causal layer.',
        'No final small deployment coefficient exists in this Transformer. beta .1 weights only the hinge; auxiliary .01 reconstructs label-free feature tokens.',
        'Recorded column_label gradient alone omits the independent icl_label path; both actual diagnostic gradients are now measured.'
    ],
    hypotheses_not_proven=[
        'The label-free feature reconstruction objective may dominate some local feature gradients, but this is not a general training trajectory attribution.',
        'LayerNorm may suppress particular label directions; it does not generally erase arbitrary label vectors.',
        'The unconstrained feature bypass and head may permit shortcut solutions; the diagnostics do not prove why optimization chose them.',
        'A changed target-aware geometry plus literal value decoder may improve local prediction, but label-response algebra does not guarantee generalization.'
    ],
    prior_mechanism_boundary='Literal convex voting already exists in LLF/local context and is a structural constraint/control, not a new general primitive.',
    next_root_selected_proposal='Rank-N-Contrast FIT target-distance geometry with an explicit literal scalar/vector label-value output path; source/tests are separate and not frozen or trained.',
    primary_RNC='https://arxiv.org/abs/2210.01189',author_RNC_code='https://github.com/kaiwenzha/Rank-N-Contrast/blob/main/loss.py',
    audit_scope=dict(models=6,FIT_panels=12,label_Jacobian_queries_per_panel=8,optimizer_steps=0,
        full_training_trajectory_rebuilt=False,query_truth_opened=False,outer_truth_opened=False,original689_opened=False,
        diagnosis_only_not_candidate=True),
    numerical_scope='Data Jacobian removes sy.detach in a value-exact copied diagnostic algebra; it is sensitivity to supplied FIT values, not the original optimizer derivative. Finite permutation/zero/shift tests use frozen original parameters.',
    protocol_repair='Independent diagnostic initially misread Attention tuple/batch API. Corrected before successful diagnostics, traceback preserved; frozen model and training unchanged.'))
print(str(P/'LABEL_PATH_INTERPRETATION.json'))
