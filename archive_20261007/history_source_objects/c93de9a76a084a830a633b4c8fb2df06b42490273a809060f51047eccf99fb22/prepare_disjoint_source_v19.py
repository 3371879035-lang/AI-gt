"""Reuse only the checked V18 rule semantics and LP prefix."""
from common import ROOT,read,write,sha
old=ROOT/'rule_ensemble_v18';dest=ROOT/'disjoint_rules_v19'
ready=read(old/'READY.json')
if sha(old/'model.py')!=ready['sources']['model.py']:raise ValueError('Checked numerical source changed')
target=dest/'rule_ops.py'
if target.exists():raise FileExistsError('Do not overwrite source preparation')
prefix=(old/'model.py').read_text(encoding='utf8').split('\nclass RuleEnsemble:',1)[0]
target.write_text(prefix+'\n',encoding='utf8')
write(dest/'UTILITY_PROVENANCE.json',dict(actual_prior=str(old/'model.py'),actual_prior_sha256=sha(old/'model.py'),
    prior_checks=ready['root_independent_checks'],prefix_before='class RuleEnsemble',utility_sha256=sha(target),
    reused='canonical interval logic, float32 indicator semantics and sparse absolute-loss numerical LP'))
print(str(target))
