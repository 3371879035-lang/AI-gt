from pathlib import Path
import hashlib,json,ast
O=Path(__file__).resolve().parent; P=O/'engineering'; P.mkdir(exist_ok=True); S=P/'previous_source_snapshot';S.mkdir(exist_ok=True)
for n in ['source.py','MANIFEST.json','PROTOCOL.json','MODEL_DECISION.md','GENERATED_ALGEBRA_REPORT.json']:
 (S/n).write_bytes((O/n).read_bytes())
s=(O/'source.py').read_text();s=s.replace("# and both query/support keys retain gradients, as in author's graph.","# and both query/support keys retain gradients in this owned adaptation.")
s=s.replace('        return prediction, dict(indices=indices, weights=weights, values=values)\n        return prediction','        return prediction')
ast.parse(s);(O/'source.py').write_text(s,encoding='utf-8')
D=O.parents[1]/'parent_world_causal_diagnostic/actual_caller'
# Correct root is same model_dream parent.
D=O.parent/'parent_world_causal_diagnostic/actual_caller'
records=[]
for p in D.iterdir():
 if p.name in ['AGGREGATE_REPORT.json','COMPLETE.json','DECODE.json']:
  raw=p.read_bytes(); obj=json.loads(raw.decode('utf-8-sig'));records.append(dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
obj=json.loads((D/'AGGREGATE_REPORT.json').read_text(encoding='utf-8-sig'))
report=dict(status='KEEP_FINITE_CROSS_MOMENT_QUESTION_WITH_PARENT_WORLD_LIMIT',bindings=records,bridges={k:v['all_rows']['residual_right_minus_left'] for k,v in obj['paired_world_bridges'].items()},gap=obj['cross_population_residual_gap']['decomposition'],new_fits=0,model_loads=0,target_decodes=0,interpretation='Parent worlds change size/membership/prep/calibration jointly. Joint latent association may reflect real fields or world-dependent residual correction; unknown. TR-OOF uses other B targets and cannot replace selection parent. Common-exclusion19 actual negative already covered; this is not that mechanism.')
(P/'DIAGNOSTIC_ABSORPTION.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
with (O/'MODEL_DECISION.md').open('a',encoding='utf-8') as f:f.write('\n## New executed zero-fit parent-world diagnosis\n\nFixed A parent change meanabs1.149317702 min and residual signflip7.45%; B change0.911186753 min/signflip5.80%. A/B signed residual gap0.527953966 decomposes into category composition0.048761738 and within-category0.479192228. This descriptive arithmetic does not isolate size from membership/preprocessing/calibration. It reinforces that learned corrections may track a parent-world artifact. Keep the finite joint-association question; no substitute TR-OOF parent, new common-exclusion recipe, or whole-pipeline LOO claim. The cross-moment does not remedy origin mismatch by construction.\n\nMechanical source v2 repairs a mistakenly reachable tuple return plus dead tensor return into the intended tensor return, and removes an unsupported author-graph equivalence comment. Old exact source and manifest preserved in engineering/previous_source_snapshot. No scientific expression changed; previous AST-only tests did not catch this return API defect, tensor contracts now required.\n')
(P/'REVISION_RECORD.json').write_text(json.dumps(dict(old_source_sha256=hashlib.sha256((S/'source.py').read_bytes()).hexdigest(),new_source_sha256=hashlib.sha256((O/'source.py').read_bytes()).hexdigest(),science_changed=False,actual_fits=0,changes=['intended tensor return API restored; old tuple return preserved','unsupported authors graph annotation corrected']),indent=2),encoding='utf-8')
print('Source v2 and diagnostic absorption saved.')
