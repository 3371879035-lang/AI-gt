from pathlib import Path
import hashlib, json
import numpy as np

ROOT=Path(r'D:\AI+钢铁4\research\overnight_cpu_20261005')
OUT=Path(__file__).parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def meta(p):
    with np.load(p,allow_pickle=False) as z:
        return {'path':str(p),'sha256':sha(p),'arrays':{k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype)} for k in z.files}}
caps={}
rows=[]
for d in range(3):
    p=ROOT/'gpu_ctes_inputs'/f'dev{d}.npz'
    with np.load(p,allow_pickle=False) as z: caps[d]={k:z[k] for k in z.files}
    c=caps[d]
    matches=[]
    for q in (ROOT/'pair_graph_20_causal_v1').glob(f'run_*/parent_capsules/dev{d}.npz'):
        with np.load(q,allow_pickle=False) as z:
            equal={k:bool(k in z and np.array_equal(c[k],z[k])) for k in ('a','b','ti','vi','pa','pb','pt','pv')}
        matches.append({'path':str(q),'sha256':sha(q),'array_equal':equal})
    rows.append({'dev':d,'capsule':meta(p),'membership':{'a_b_disjoint':len(np.intersect1d(c['a'],c['b']))==0,'a_b_union_is_ti':bool(np.array_equal(np.sort(np.r_[c['a'],c['b']]),np.sort(c['ti']))),'ti_vi_disjoint':len(np.intersect1d(c['ti'],c['vi']))==0,'a_rows':len(c['a']),'b_rows':len(c['b']),'ti_rows':len(c['ti']),'vi_rows':len(c['vi'])},'origin_capsule_matches':matches})
cross=[]
for dst in range(3):
    vi=caps[dst]['vi']
    for src in range(3):
        a=caps[src]['a']
        shuffled=np.arange(len(a)); np.random.default_rng(20261005+src).shuffle(shuffled)
        parts=np.array_split(shuffled,3)
        cross.append({'destination_dev':dst,'source_dev':src,'destination_outer_rows_inside_source_a':int(len(np.intersect1d(vi,a))),'destination_outer_rows_inside_source_b':int(len(np.intersect1d(vi,caps[src]['b']))),'source_segment_feedback_intersections':[int(len(np.intersect1d(vi,a[parts[seg%3]]))) for seg in range(4)]})
pools=[]
for name in ('V9_PROGRAM_REPLAY_POOL.json','V10_PROGRAM_REPLAY_POOL.json'):
    p=ROOT/name
    z=json.loads(p.read_text(encoding='utf-8'))
    programs=z.get('programs',[])
    sortedp=sorted(programs,key=lambda r:r.get('reward',-1e9),reverse=True)
    import re
    def source_dev(r):
        s=str(r.get('dev',r.get('source','')))
        m=re.search(r'dev([0-2])',s)
        return m.group(1) if m else '?'
    src_counts={str(d):sum(source_dev(r)==str(d) for r in programs) for d in range(3)}
    pools.append({'path':str(p),'sha256':sha(p),'keys':list(z),'count':len(programs),'member_keys':list(programs[0]) if programs else [],'member_dev_counts':src_counts,'top24_dev_counts':{str(d):sum(source_dev(r)==str(d) for r in sortedp[:24]) for d in range(3)},'global_pool_used_by_each_dev':name.startswith('V10') or name.startswith('V11')})
dataset=Path(r'D:\AI+钢铁2\research\20261002_until22\data\dataset.npz')
report={'schema':'program_capsule_metadata_audit_v1','dataset':meta(dataset),'capsules':rows,'cross_fold_feedback':cross,'replay_pools':pools,'raw_rows_printed':False,'training_started':False}
(OUT/'METADATA_FACTS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
