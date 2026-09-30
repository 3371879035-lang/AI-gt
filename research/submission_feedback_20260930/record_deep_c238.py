"""Record the user-reported result only after matching the uploaded CSV and ZIP."""
from pathlib import Path
import json,hashlib,zipfile
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    uploaded=Path(r'C:\Users\huani\Downloads\1bc08ff8-14e9-4506-83c4-7b6b086b7c28_求放过-bf-tap-predict-round2.zip')
    with zipfile.ZipFile(uploaded) as z:
        assert z.namelist()==['result.csv'];csv_sha=hashlib.sha256(z.read('result.csv')).hexdigest()
    original=read(REPO/'releases/five_candidates_20260930/CANDIDATE_INDEX.json')
    candidate=next(c for c in original['candidates'] if c['csv_sha256']==csv_sha)
    assert candidate['candidate']=='02_deep_c238_Rebuilt' and sha(uploaded)==candidate['zip_sha256']
    parent=read(REPO/'T2_repro_kit/MANIFEST.json')
    # Explicit values are the user's reported official receipts, never local scores.
    record={'candidate':candidate['candidate'],'identification':'Uploaded ZIP and inner CSV both exactly match the frozen deliverable',
        'uploaded_zip':str(uploaded),'zip_sha256':sha(uploaded),'csv_sha256':csv_sha,
        'receipt_provenance':'User-pasted platform result; no live account query',
        'reported_receipt':{'split':'synthetic_round2_v2','samples':322,'wmape_iron':0.035057,'wmape_time':0.034964,
            'score':96.499,'answer_sha256':'ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7'},
        'historical_best_user_reported_receipt':{'candidate':'T2_6seed_ProductTime','wmape_iron':0.035057,'wmape_time':0.034711,'score':96.5116},
        'reported_score_difference_vs_historical_best':96.499-96.5116,
        'reported_time_wmape_difference':0.034964-0.034711,
        'time_wmape_relative_increase_percent':100*(0.034964/0.034711-1),
        'outcome':'Failed to improve the historical best on this submission',
        'do_not_resubmit_identical_csv':True,
        'no_training_or_label_inversion_from_official_receipt':True,
        'mechanistic_cause_not_proven':'The aggregate score cannot distinguish overfitting, calibration bias, or other generalisation errors.'}
    save(ROOT/'DEEP_C238_OFFICIAL_RECEIPT.json',record)
    review={'candidate':candidate['candidate'],'result_receipt':record['reported_receipt'],'former_sequential_testing_order_withdrawn':True,
        'recommendation_errors':['The archived world already had a slightly negative matched local T2 comparison; its stronger priority was insufficiently justified.',
            'Isolated-process reconstructed models changed the fitting realisation; archived world validation was not a fresh validation of those reconstructed candidates.',
            'Parameter reload, exact inference reproduction and valid ZIP formatting show engineering reproducibility, not efficacy.',
            'deep_c238 retains the additive/product-augmented backbone and increases depth to4; it is not an Attention model or a newly designed backbone.'],
        'action':'Record this recipe as an official failed improvement, retire its identical ZIP from the remaining test list, and review unsubmitted candidates separately. Do not turn one failed additive-depth recipe into a conclusion about all neural architectures.',
        'remaining_candidates_unscored':True,'no_positive_local_score_requirement_imposed':True,
        'new_recommendation_basis':'Explicit evidence about the actual reconstructed recipe against the matched local parent, structural diversity, and correctly attributed official outcomes.',
        'historical_best_not_replaced_by_this_result':True,'current_source_data_or_parameters_changed':False}
    save(ROOT/'RECOMMENDATION_REVIEW.json',review)
    for dirname in ('five_candidates_20260930','five_candidates_20260930_late'):
        release=REPO/'releases'/dirname
        save(release/'SUBMISSION_STATUS.json',{'submitted_csv_sha256':csv_sha,'candidate':candidate['candidate'],'user_reported_official_score':96.499,
            'identical_candidate_present_in_this_bundle':True,'do_not_repeat_identical_csv':True,
            'old_sequential_priority_withdrawn':True,'other_candidate_official_results_not_yet_received':True})
    print(json.dumps({'identified_candidate':candidate['candidate'],'score':96.499,'score_difference':record['reported_score_difference_vs_historical_best'],
        'time_error_relative_increase_percent':record['time_wmape_relative_increase_percent'],'record':str(ROOT/'DEEP_C238_OFFICIAL_RECEIPT.json')},ensure_ascii=False))

if __name__=='__main__':main()
