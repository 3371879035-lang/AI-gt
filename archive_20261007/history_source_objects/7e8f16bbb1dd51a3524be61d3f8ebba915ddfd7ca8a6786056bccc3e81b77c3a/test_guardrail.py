from guardrail import evaluate_family

def test_promotes_stable_candidate():
    r=evaluate_family([.012,.010,.008,.015,.009],[.011,.006,.007,.013,.009],3)
    assert r['promote'] is True

def test_rejects_tail_risk_even_when_mean_positive():
    r=evaluate_family([.03,.03,.03,.03,-.02],[.02,.02,.02,.02,-.015],2)
    assert r['promote'] is False and 'worst_fold' in r['reasons']

def test_rejects_search_exposed_micro_gain():
    r=evaluate_family([.0015,.0013,.0014,.0012,.0016],[.0014,.0012,.0013,.0015,.0011],200)
    assert r['promote'] is False
