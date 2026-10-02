"""Record source-reviewed new function-class hypothesis, not an implemented model."""
from datetime import datetime
from common import ROOT,read,write,sha
prior=[]
for name in ('axial_origin_v30','grande_origin_v31'):
    p=ROOT/name/'ROOT_CURVE_INTERPRETATION.json';r=read(p)
    if r['status']!='root_interpretation_complete_not_promoted':raise ValueError('Actual prior evidence incomplete')
    prior.append(dict(phase=name,review_sha256=sha(p),strong_comparison=r['matched_actual_outer_winners'],promoted=False))
proposal=dict(status='primary_source_and_narrow_homology_reviewed_not_implemented',
    created=datetime.now().astimezone().isoformat(),source_written=False,engineering_checks_complete=False,
    independent_freeze_complete=False,training_started=False,actual_official_score=None,
    primary_sources=['https://github.com/aigc-apps/AMFormer',
        'https://arxiv.org/html/2402.02334v1',
        'https://raw.githubusercontent.com/aigc-apps/AMFormer/main/models/AM_Former.py',
        'https://raw.githubusercontent.com/aigc-apps/AMFormer/main/models/Attention/blocks.py'],
    inspected_primary_sections='Paper4.1eq2-4/4.2prompt queries; author Transformer33-75 and MemoryBlock279-394.',
    actual_negative_ancestors=prior,
    hypothesis='Change the intra-row feature function class to learned sparse additive and log/exponential multiplicative attention. No claim that previous failure is caused by missing multiplication.',
    author_source_difference=[
        'Paper log(ReLU(x)+epsilon), while current author MemoryBlock uses log(ReLU(x)+1). Declare the selected algebra rather than silently treating them as identical.',
        'Current author top-k branch gathers projected values and learns grouped gather coefficients, rather than exactly paper masked softmax weighted aggregation.',
        'Current author code338/388-390 uses global x.min()/x.max() across the batch before exp. Direct adoption would make prediction depend on other query rows and the zero-range case needs handling.',
        'Independent adaptation must avoid query-batch min/max. Use explicitly bounded per-row log/exponential arithmetic, record saturation, test analytical behavior and gradients.'
    ],
    narrow_homology=dict(searched_directories=['research/bold_search_20261002','research/afternoon_dream_20261001',
        'research/evening_dream_20261001','research/aggressive_origin_20261002'],
        search_terms=['AMFormer','multiplicative attention','arithmetic attention','log-scaled embeddings','log/ReLU'],
        result='No matching learned sparse log/exponential attention implementation found in this limited search.',
        known_related='Actual ProductAugmented/T2, bilinear interaction and tensor functions already exist. Do not rename fixed explicit pair coordinates as new arithmetic attention.',
        entire_project_novelty_claim=False),
    proposed_controls=[
        'Same allocation/init/update budget two additive streams vs additive plus multiplicative stream isolates arithmetic from simply adding a branch.',
        'Data-conditioned queries vs learned shared prompt queries with identical feature count and fixed sparse top-k isolates prompt routing.',
        'Learned additive/multiplicative interaction with optional same-aux numeric-PC, evaluated by actual own-inner feedback only.',
        'Raw22 independent direct dual and lawful row-excluded FIT OOF Time-only output offset; actual T2/forest and exact V28 neural controls.'
    ],
    required_engineering_checks=[
        'Positive log/exponential forward/inverse and exact tiny weighted-geometric algebra; finite outputs and actual gradients.',
        'Top-k mask support/probability mass and tie behavior; query/support label roles are not conflated with prompt feature indices.',
        'Per-row fusion has no query-batch min/max/statistics; grouping/permutation inference within declared numeric tolerance.',
        'FIT preprocessing only; direct NaN parent slots ignored; Time initial parent and oldIron exact.',
        'Actual same-init/exposure controls, model save/load, own-inner freeze and label-blind refit gates before metric truth.'
    ],
    limitations=['Architecture inspiration only, not author complete implementation or full paper performance.',
        'No external weights, data, synthetic prior training or online inference.',
        'Official96.53 is a requested goal, never a fit/epoch/policy reward or calibrated prediction.',
        'All local development folds are reused; original689 remains sealed; noise floor uncalibrated.',
        'No result or submission candidate exists for this proposed line.'])
write(ROOT/'ARITHMETIC_INTERACTION_ORIGIN_PROPOSAL.json',proposal)
scout=read(ROOT/'GITHUB_METHOD_SCOUT_20261002.json')
scout['authors_repositories']=[r for r in scout['authors_repositories'] if r['name']!='AMFormer']
scout['authors_repositories'].append(dict(name='AMFormer',url=proposal['primary_sources'][0],
    primary_report=proposal['primary_sources'][1],mechanism='Sparse additive/multiplicative feature attention with shared prompt queries.',
    actual_status='Author equations/source and narrow history checked; batch-global normalization adaptation required. Proposal only, not implemented/trained.',
    proposal_sha256=sha(ROOT/'ARITHMETIC_INTERACTION_ORIGIN_PROPOSAL.json')))
write(ROOT/'GITHUB_METHOD_SCOUT_20261002.json',scout)
publisher=ROOT/'publish.py';text=publisher.read_text(encoding='utf8')
if "'ARITHMETIC_INTERACTION_ORIGIN_PROPOSAL.json'" not in text:
    text=text.replace('AGG={',"AGG={'ARITHMETIC_INTERACTION_ORIGIN_PROPOSAL.json',",1)
    publisher.write_text(text,encoding='utf8')
print(dict(proposal_saved=True,actual_implementation_or_training_started=False))
