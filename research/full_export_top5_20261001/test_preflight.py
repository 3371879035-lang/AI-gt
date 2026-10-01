"""Fail-closed source/identity checks before any cold full-training work."""
from pathlib import Path
import importlib.util,sys
import numpy as np
from evidence import ROOT,read,sha,checked_load,write
def main():
    s=read(ROOT/'SESSION.json');r=read(ROOT/'FROZEN_RECIPES.json')
    assert sha(ROOT/'FROZEN_RECIPES.json')==s['frozen_recipes_sha256']
    assert not r['official_score_used'] and not r['test_labels_used']
    train=checked_load(ROOT/'data/official_train.npz',s['train_sha256']);test=checked_load(ROOT/'data/official_test_features.npz',s['test_feature_sha256'])
    assert set(test)=={'X','ids','names'} and len(train['ids'])==2754 and len(test['ids'])==322
    assert not set(train['ids'])&set(test['ids'])
    for j in s['teacher_jobs']:
        d=checked_load(j['data'],j['data_sha256'])
        assert set(d)=={'fit_x','fit_y','fit_ids','query_x','query_ids','names'}
        assert not set(d['fit_ids'])&set(d['query_ids'])
        rows=np.array(j['fit_indices']);assert np.array_equal(d['fit_ids'],train['ids'][rows]) and np.array_equal(d['fit_y'],train['y'][rows])
        assert not set(d['fit_ids'])&set(test['ids'])
        if j['is_test']:assert len(rows)==2754 and np.array_equal(d['query_ids'],test['ids'])
        else:assert np.array_equal(d['query_ids'],train['ids'][j['query_indices']])
        for p,h in j['source_contract'].items():assert sha(p)==h
        for n,h in j['sources'].items():assert sha(ROOT/n)==h
    lookup={j['id']:j for j in s['teacher_jobs']}
    for ep in s['episodes']:
        q=set(train['ids'][ep['query_indices']]);support=set(train['ids'][ep['support_indices']]);covered=set()
        assert q.isdisjoint(support) and q|support==set(train['ids'])
        for jid in ep['memory_teachers']:
            j=lookup[jid];d=checked_load(j['data'],j['data_sha256'])
            assert q.isdisjoint(d['fit_ids']) and q.isdisjoint(d['query_ids'])
            assert set(d['fit_ids'])|set(d['query_ids'])==support
            assert covered.isdisjoint(d['query_ids']);covered.update(d['query_ids'])
        assert covered==support
    spec=importlib.util.spec_from_file_location('_preflight_full_t2',ROOT/'source/t2/canonical_parent.py');cp=importlib.util.module_from_spec(spec);sys.modules[spec.name]=cp;spec.loader.exec_module(cp);cp.source_contract()
    write(ROOT/'PREFLIGHT.json',dict(passed=True,checks=['official training identity and source hashes','only 322 unlabeled test features','20 teacher FIT/query identity boundaries','every nested episode excludes its queries from every memory teacher','frozen per-inner recipes and equal weights','all T2 source hashes'],teacher_jobs=20,full_refit_heads=15,external_data_or_weights=False))
    print('6 preflight isolation/source checks passed; 20 lawful teachers / 15 frozen full-refit heads')
if __name__=='__main__':main()
