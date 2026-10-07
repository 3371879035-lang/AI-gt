"""Freeze and decode one fixed spout1 ensemble diagnostic from reviewed model outputs.
This does not train, run third-party code, fit offsets, or tune using official scores.
"""
import csv
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIT = HERE / 'deepseek_revision_audit_20261003/acceptance_3dfcdacf45d5/CACHE_FORMULA_REVIEW.json'
BASE = Path(r'D:\AI+钢铁\research\deepseek_five_audit_20261002\e235_artifact\independent_1\求放过_bf_tap_predict_round2.zip')
META = Path(r'D:\AI+钢铁\复赛_test\test_samples(1).csv')
OUT = HERE / 'spout1_pool141_no_alignment_v1'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def ref(p):
    return {'path': str(p), 'sha256': sha(p)}

def write(name, value):
    p = OUT / name
    with p.open('x', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    return ref(p)

assert sha(AUDIT) == 'c90820823b193c7afa3fe0d2b2b3273686f0bf14603e15785864a6e28da829de'
assert sha(BASE) == '010e0e6acd4cf612dd646fa9c77d6196f9af3f22444b02a343c8891a15cd4d7a'
assert sha(META) == '0f90e5f017d49c50b9e5e5cb333b4c000cfe4173136562f112d159de834540e8'
audit = json.loads(AUDIT.read_text(encoding='utf-8-sig'))
assert audit['matched_keys'] == 141 and audit['decimal10_strings_exact'] is True
OUT.mkdir(exist_ok=False)
(OUT/'inputs/bank').mkdir(parents=True)
shutil.copyfile(BASE, OUT/'inputs/E235.zip')
shutil.copyfile(META, OUT/'inputs/test_samples.csv')
items = []
for row in audit['source_prediction_refs']:
    src = Path(row['full']['path'])
    assert sha(src) == row['full']['sha256']
    key = row['key']
    assert all(part.replace('_','').isalnum() for part in key)
    name = '__'.join(key)+'.npz'
    dst = OUT/'inputs/bank'/name
    shutil.copyfile(src, dst)
    assert sha(dst) == row['full']['sha256']
    items.append({'key': key, 'file': 'inputs/bank/'+name, 'sha256': sha(dst),
                  'source': row['full']})
decoder = '''import argparse,csv,hashlib,io,json,math,zipfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
m=json.loads((HERE/'RECIPE.json').read_text(encoding='utf-8'))
for x in m['inputs']:
    assert sha(HERE/x['file'])==x['sha256']
with zipfile.ZipFile(HERE/'inputs/E235.zip') as z:
    assert z.namelist()==['result.csv'];rows=list(csv.reader(io.StringIO(z.read('result.csv').decode('utf-8-sig'))))
with (HERE/'inputs/test_samples.csv').open(encoding='utf-8-sig',newline='') as f:meta=list(csv.DictReader(f))
assert len(rows)==323 and [r[0] for r in rows[1:]]==[r['sample_id'] for r in meta]
vectors=[]
for item in m['members']:
    path=HERE/item['file'];assert sha(path)==item['sha256']
    with np.load(path,allow_pickle=False) as z:
        pred=np.asarray(z['pred'],dtype=np.float64)
        assert pred.shape==(322,2) and np.isfinite(pred).all()
        vectors.append(pred[:,1].copy())
assert len(vectors)==141
pooled=np.mean(np.stack(vectors),axis=0)
out=Path(a.output);out.mkdir(exist_ok=False)
lines=[','.join(rows[0])+'\\n']
changed=0
for r,meta_row,new in zip(rows[1:],meta,pooled):
    if meta_row['spout_no']=='1':
        assert math.isfinite(float(new)) and float(new)>0
        value='%.10f'%new;changed+=1
    else:
        assert meta_row['spout_no']=='2';value=r[2]
    lines.append(','.join([r[0],r[1],value])+'\\n')
assert changed==164
blob=''.join(lines).encode('utf-8');(out/'result.csv').write_bytes(blob)
info=zipfile.ZipInfo('result.csv',date_time=(2026,10,3,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o600<<16
name='求放过_SP1_POOL141_bf_tap_predict_round2.zip'
with zipfile.ZipFile(out/name,'w') as z:z.writestr(info,blob,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
print(json.dumps({'csv_sha256':hashlib.sha256(blob).hexdigest(),'zip_sha256':sha(out/name),'path':str(out/name),'spout1_rows':164,'spout2_rows':158,'training_updates':0,'saved_model_inference_calls':0,'cached_function_decodes':1},ensure_ascii=False))
'''
(OUT/'decode_fixed_route.py').write_text(decoder,encoding='utf-8',newline='\n')
recipe = {'schema': 'fixed_spout1_pool141_diagnostic_recipe_v1',
          'formula': 'Iron=E235; Time=mean141 reviewed full-trained prediction bank for realspout1; Time=E235 literal for realspout2. No centering, blendweight, fitted offset or ID-specific corrections.',
          'members': items, 'ordered_member_keys_sha256': audit['ordered_keys_sha256'],
          'inputs': [{'file':'inputs/E235.zip','sha256':sha(BASE)},
                     {'file':'inputs/test_samples.csv','sha256':sha(META)}],
          'decoder_sha256': sha(OUT/'decode_fixed_route.py'), 'cache_formula_review':ref(AUDIT),
          'official_test_release':'synthetic_round2_v2', 'new_training_updates':0,
          'qualification':'diagnostic_function_reconstruction_only_not_new_retraining_or_saved_model_inference',
          'model_state_and_original_training_input_version_independently_verified':False,
          'original_full_bank_fields':['pred','selected_epochs'],
          'member_models_not_serialized_in_this_archive':True,
          'exact_E235_model_source_not_recovered':True,
          'history_prediction_as_training_supervision':False,
          'official_truth_or_score_used_to_choose_rule':False}
recipe_ref=write('RECIPE.json',recipe)
freeze=write('FREEZE.json',{'schema':'spout1_fixed_diagnostic_function_freeze_v1',
    'status':'frozen_before_any_official_submission_or_feedback',
    'recipe':recipe_ref,'decoder':ref(OUT/'decode_fixed_route.py'),
    'scientific_question':'Does replacing only spout1 Time by this fixed141-member bank improve the official Time numerator versus already-submitted E235? AllIron and spout2Time are held exact.',
    'official_baseline_human_reported':{'score':96.5136,'wmape_iron':0.035057,'wmape_time':0.034671,
        'answer_sha256':'ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7'},
    'no_claim_of_96_52_or_gain':True,'official_upload_performed':False,
    'allowed_feedback_use':'One fixed pipeline comparison and broad research priority only; no official-driven fitting, epoch, seed, blendweight, offset selection or hidden-label inversion.',
    'limitations':['141 is member records, not141 independent algorithms.',
        'Local T2 metrics are not matched local E235 metrics.',
        'This archive reconstructs the cached output combiner, not141 original model training/inference.',
        'Original cache records lack input-version and ordered-ID signatures; current source data/order are checked separately.',
        'Historical689 is reused and cannot be described as a fresh scientific blind holdout.']})
print(json.dumps({'freeze':freeze,'recipe':recipe_ref,'decoder':ref(OUT/'decode_fixed_route.py')},ensure_ascii=False))
