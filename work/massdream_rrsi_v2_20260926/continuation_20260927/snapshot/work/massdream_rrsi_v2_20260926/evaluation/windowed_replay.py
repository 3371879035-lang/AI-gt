"""Replay every realized research window instead of starving late experiments.

Windows share the same dataset and are NOT independent validation worlds. Prior
completed nodes are initial context only. Each window receives the same fixed
known-cost recipe budget; never peek at the cost/outcome of an unexecuted job.
"""
from __future__ import annotations
import copy,math
from collections import defaultdict
from datetime import datetime

KEYS=('delta_score','delta_iron','delta_time')


def stamp(v):
    if isinstance(v,(int,float)) and math.isfinite(v):return float(v)
    if isinstance(v,str):
        try:return datetime.fromisoformat(v.replace('Z','+00:00')).timestamp()
        except ValueError:pass
    return None


def known(n):
    a,b=stamp(n.get('started_at')),stamp(n.get('completed_at'))
    return (n.get('status')=='completed' and n.get('split_role','development')=='development'
            and not n.get('historical_partial',False) and n.get('evidence_group')
            and a is not None and b is not None and b>=a and isinstance(n.get('recipe'),dict)
            and all(isinstance(n.get('outcome',{}).get(k),(float,int)) and math.isfinite(n['outcome'][k]) for k in KEYS))


def classify(n):
    if n.get('replay_window'):return n['replay_window']
    ident=n['id']
    if ident.startswith('search_'):return 'continuation_measured_search'
    if ident.startswith('cal:'):
        return 'diagnostic_full_teacher' if n['recipe'].get('teacher_kind')=='v20y_full' else 'diagnostic_component_teacher'
    if ident.startswith(('r00_','r01_','r02_')):return 'archived_'+ident[:3]
    return 'recorded_other'


def build_windows(history):
    ids=[n['id'] for n in history]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate history identity')
    observed=[copy.deepcopy(n) for n in history if known(n)]
    grouped=defaultdict(list)
    for n in observed:grouped[classify(n)].append(n)
    windows=[]
    for name,nodes in sorted(grouped.items()):
        start=min(stamp(n['started_at']) for n in nodes);inside={n['id'] for n in nodes}
        context=[n for n in observed if n['id'] not in inside and stamp(n['completed_at'])<=start]
        windows.append({'window_id':name,'start':start,'nodes':nodes,'initial_context':context,
                        'context_rule':'completed before the first launch of this recorded window only',
                        'budget_unit':'known-cost recipe evaluation','independent_validation_world':False})
    return windows


def replay_window(program,window,budget):
    if not isinstance(budget,int) or budget<0:raise ValueError('Use an integer recipe-count budget')
    nodes=window['nodes'];context=window['initial_context'];clock=window['start'];seen={n['id']:n['outcome'] for n in context}
    done=set();events=[];best=dict.fromkeys(KEYS,0.);area=0.;desired=program.get('recipe',{});target=program.get('objective','delta_score')
    if target not in KEYS:raise ValueError('Unknown replay objective')
    while len(done)<budget:
        available=[n for n in nodes if n['id'] not in done and (not n.get('parent_id') or n['parent_id'] in seen)]
        if not available:break
        ready=[n for n in available if stamp(n['started_at'])<=clock]
        if not ready:
            clock=max(clock,min(stamp(n['started_at']) for n in available));continue
        def priority(n):
            # Read no candidate outcome here. Parent outcome was revealed earlier.
            similarity=sum(n['recipe'].get(k)==desired.get(k) for k in ('family','target','representation'))
            pg=seen.get(n.get('parent_id'),{}).get(target,0.)
            return (-similarity,-pg,stamp(n['started_at']),n['id'])
        n=min(ready,key=priority);launch=clock
        clock=max(stamp(n['completed_at']),clock+stamp(n['completed_at'])-stamp(n['started_at']))
        done.add(n['id']);seen[n['id']]=n['outcome']
        for k in KEYS:best[k]=max(best[k],n['outcome'][k])
        area+=best[target]
        events.append({'node_id':n['id'],'launched_at':launch,'revealed_at':clock,'outcome':n['outcome'],'cost':1.})
    return {'window_id':window['window_id'],'initial_observation_ids':sorted(n['id'] for n in context),
            'events':events,'best':best,'executed_count':len(events),'consumed_cost':len(events),
            'area_under_best':area,'blocked_count':len(nodes)-len(done)}


def replay_pool(program,windows,budget_per_window=12):
    reports=[replay_window(program,w,budget_per_window) for w in windows];den=max(1,len(reports))
    return {'program_id':program['program_id'],'best':{k:sum(r['best'][k] for r in reports)/den for k in KEYS},
            'area_under_best':sum(r['area_under_best'] for r in reports)/den,
            'consumed_cost':sum(r['consumed_cost'] for r in reports)/den,
            'executed_count':sum(r['executed_count'] for r in reports),
            'visited_node_ids':sorted({e['node_id'] for r in reports for e in r['events']}),
            'windows':reports,'budget_per_window':budget_per_window,'window_count':len(windows),
            'proposal_outcome':None,'unknown_proposal_reward':None,
            'scope':'Equal-weight recorded stage windows with past-only context; same dataset, not independent worlds'}
