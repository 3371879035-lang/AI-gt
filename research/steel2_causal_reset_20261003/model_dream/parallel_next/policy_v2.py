"""Independent fresh source branches may run while unrelated families pending.
Outcome ranking consumes only reviewed complete-family prefix events.
"""
def decide(observation):
    complete=[r for r in observation['prefix'] if r['feedback'].get('valid') and r['feedback'].get('family_complete',False) and r['feedback'].get('root_reviewed',False)]
    families={r['family'] for r in complete}
    active=set(observation.get('active_families',[]))
    frontier=[n for n in observation['eligible'] if n.get('source_hashes') and n.get('hypotheses') and n.get('source_gate_passed',False) and n['family'] not in active]
    fresh=[n for n in frontier if n['family'] not in families and n.get('independent_of_active',False)]
    if observation['remaining_attempts']<=0:return {'select':[],'stop':True,'reason':'Budget exhausted; model review required'}
    if fresh:
        ordered=sorted(fresh,key=lambda n:(n['depth'],n['ordinal']))
        selected=[];chosen=set()
        for n in ordered:
            if n['family'] not in chosen and len(selected)<observation['remaining_attempts']:
                selected=selected+[n['id']];chosen=chosen|{n['family']}
        return {'select':selected,'stop':False,'reason':'Reviewed independent new source families; no pending-family outcome consumed'}
    if active:return {'select':[],'stop':False,'reason':'Wait for active complete controls; no eligible independent branch'}
    return {'select':[],'stop':True,'reason':'No fresh reviewed structural mechanism; model source revision required'}
