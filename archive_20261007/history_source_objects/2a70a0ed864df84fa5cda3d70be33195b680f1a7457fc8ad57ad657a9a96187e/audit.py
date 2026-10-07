"""Read-only audit of the five user-supplied DeepSeek submission artifacts.

Does not execute foreign generators, train models, or write to their directories.
All reports go beside this script. NPZ files are read without pickle.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import csv, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np

R = Path('D:/AI+钢铁1')
OWN = Path('D:/AI+钢铁')
OUT = Path(__file__).resolve().parent
SOURCES = {}

def read(path):
    data = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(data).hexdigest()
    return data

def npz(path):
    data = read(path)
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}

def js(path):
    return json.loads(read(path).decode('utf-8-sig'))

def csv_data(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))

def stat(a):
    a = np.asarray(a, float)
    return {'mean': float(a.mean()), 'min': float(a.min()), 'max': float(a.max()),
            'improved': int((a < 0).sum()), 'count': int(a.size), 'values': a.tolist()}

data = R/'repro_repo/work/v20y_final_20260926/data'
train = csv_data(read(data/'train_samples.csv'))
test = csv_data(read(data/'test_samples.csv'))
y = np.array([float(r['tap_time_len']) for r in train])
testids = [r['sample_id'] for r in test]
F = ('dev0', 'dev1', 'dev2')
protocols = [R/'repro_repo/work/agent_dream_20260927_v4/evidence/r19b'/f/'PROTOCOL.json' for f in F[:2]]
protocols.append(R/'repro_repo/work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')
folds = {f: js(p)['fold'] for f, p in zip(F, protocols)}
valid = {f: np.asarray(folds[f]['valid'], int) for f in F}
sub = np.unique(np.concatenate(list(valid.values())))
fc = np.full(len(train), -1)
pos = np.full(len(train), -1)
for i, f in enumerate(F):
    fc[valid[f]] = i
    pos[valid[f]] = np.arange(len(valid[f]))

def assemble(byfold):
    a = np.zeros(len(sub))
    for i, f in enumerate(F):
        m = fc[sub] == i
        a[m] = byfold[f][pos[sub[m]]]
    return a

pools = [R/'research/overnight_20260929_new/pool', OWN/'research/overnight_20260929/pool',
         R/'research/a4/pool', R/'research/a3/pool']
def old(tag, seed, fold):
    name = '%s__%s__%s.npz' % (tag, seed, fold)
    for p in pools:
        if (p/name).is_file():
            return npz(p/name)['time']
    raise FileNotFoundError(name)

kitroot = R/'research/lineUnion/T5_union29_kit/model'
kit = js(kitroot/'members.json')
MEM = np.stack([assemble({f: old(m['tag'], m['seed'], f) for f in F}) for m in kit])
M6 = assemble({f: np.stack([old('base', s, f) for s in (260927,260928,260931,260932,260933,260934)]).mean(0) for f in F})
def mdv(f):
    root = R/'repro_repo/work/agent_dream_20260927_v4/evidence/r19b'/f
    if f == 'dev2' and not (root/'champion_development_reference.npz').exists():
        alternative = R/'repro_repo/work/structural_dream_20260927_r11_logsmooth/runs/dev2'
        if (alternative/'champion_development_reference.npz').exists():
            root = alternative
    refpath = root/'champion_development_reference.npz'
    if refpath.exists():
        ref = npz(refpath)['pred'][:,1]
    else:
        ref = npz(root/'MATCHED.npz')['baseline'][:,1]
    ch = []
    for s in (260927,260928):
        cp = root/'jobs'/('champion_expert_%d'%s)/'prediction.npz'
        if f == 'dev2' and not cp.exists():
            cp = R/'repro_repo/work/structural_dream_20260927_r11_logsmooth/runs/dev2/jobs'/('champion_expert_%d'%s)/'prediction.npz'
        z = npz(cp)
        ch.append(z['raw'][:,1] if 'raw' in z else z['pred'][:,1])
    return 2.0*ref - np.mean(ch, 0)
MDV = assemble({f: mdv(f) for f in F})
T2 = .5*MDV+.5*M6
yb = y[sub]

def fold_column(n):
    if n.startswith('kit_'):
        return MEM[int(n.split('_')[1])]
    if n.startswith('v18_'):
        idx = int(n.split('_')[1]); by = {}
        for f in F:
            path = R/'research/v20y_retrain/folds'/('fold_%s.npz'%f) if idx == 1 else R/'research/v20ypool'/('v%d__%s.npz'%(idx,f))
            z = npz(path)
            assert np.array_equal(z['va'], valid[f]), str(path)
            by[f] = z['e'][:,1]
        return assemble(by)
    if n.startswith('d') and n[1:].isdigit():
        root, tag, seed = R/'research/newpool2', 'd16', int(n[1:])
    elif n.startswith('c8_'):
        root, tag, seed = R/'research/cfgpool', 'c8', int(n.split('_')[1])
    elif n.startswith(('t','r')) and n[1:].isdigit():
        root, tag, seed = R/'research/rndpool', '%s%04d'%(n[0],int(n[1:])), 350000+int(n[1:])
    elif n == 'v_ep500':
        root, tag, seed = R/'research/newpool3', n, 270005
    else:
        root, tag, seed = R/'research/newpool4', n, 280000+int(n[1:])
    return assemble({f: npz(root/'pool'/('%s__%d__%s.npz'%(tag,seed,f)))['time'] for f in F})

savedA = npz(R/'research/stack3_A.npz')
names = list(map(str, savedA['names']))
A = np.stack([fold_column(n) for n in names], 1)
parts = []
for seed in range(1,7):
    order = sub[np.random.RandomState(seed).permutation(len(sub))]
    for i in range(5):
        va = np.isin(sub, order[i::5]); parts.append((va, ~va))

weights = {k: npz(R/'research'/('%s_weights.npz'%k)) for k in ('stack','stack2','stack3','unc')}
metrics = {}
for k, z in weights.items():
    ix = [names.index(str(n)) for n in z['names']]
    w = z['w']; base = A[:,ix] @ w
    local = {}
    for lam in (1.0,1.25):
        q = T2 + lam*(base-T2); q -= q.mean()-T2.mean()
        d = np.abs(yb-q)-np.abs(yb-T2)
        local[str(lam)] = {'dMAE': float(d.mean()), 'partitions': stat([d[va].mean() for va,tr in parts]),
                          'max_partition_mean_shift': max(abs(float((q-T2)[va].mean())) for va,tr in parts)}
    fam = {fam: float(w[[i for i,n in enumerate(z['names']) if str(n).startswith(prefix)]].sum()) for fam,prefix in [('V18','v18_'),('V7','m00'),('kit','kit_'),('trust','t'),('d16','d'),('c8','c8_')]}
    metrics[k] = {'components':len(w), 'active_gt_1e4':int((np.abs(w)>1e-4).sum()), 'sum_w':float(w.sum()),
                  'negative':int((w<0).sum()), 'L1':float(np.abs(w).sum()), 'min':float(w.min()), 'max':float(w.max()),
                  'base_MAE':float(np.abs(yb-base).mean()), 'family_weight_sums':fam, 'local':local}

t2rows = csv_data(read(R/'T2_repro_kit/result.csv'))
t2ids = [r['sample_id'] for r in t2rows]
fullT2 = np.array([float(r['pred_tap_time_len']) for r in t2rows])
parents = npz(R/'research/v20y_retrain/deploy_parents.npz')
iron175 = parents['e'][:,0]+1.75*(parents['a'][:,0]-parents['e'][:,0])

def full_column(n):
    if n.startswith('kit_'):
        p = kitroot/'experts'/kit[int(n.split('_')[1])]['npz']; key='pred'
    elif n.startswith('v18_'):
        i = int(n.split('_')[1])
        if i == 1:
            return np.array([float(r['pred_tap_time_len']) for r in csv_data(read(R/'research/v20y_retrain/pred_new/result.csv'))])
        p = R/'research/v20ypool'/('v%d_full.npz'%i); key='e'
    elif n.startswith('c8_'):
        p = R/'research/cfgpool'/('pred_c8_%d_full.npz'%int(n.split('_')[1])); key='pred'
    elif n.startswith('m00'):
        p = R/'research/newpool4'/('pred_%s_full.npz'%n); key='pred'
    elif n.startswith('d') and n[1:].isdigit():
        p = R/'research/newpool2'/('pred_%s_full.npz'%n[1:]); key='pred'
    elif n.startswith(('t','r')) and n[1:].isdigit():
        p = R/'research/rndpool'/('pred_%s%04d_full.npz'%(n[0],int(n[1:]))); key='pred'
    elif n == 'v_ep500':
        p = R/'research/newpool3/pred_v_ep500_full.npz'; key='pred'
    else: raise ValueError(n)
    return npz(p)[key][:,1]

targets = [
 ('unc',1.25,7831,'15d2609681a86dc9473ab0d8dd7c07ab4bc111d6e8ee02785fae2e2e48d53e95','bdbfcc1a6a8816affabb872709083b3828735e88013aab13f6c3b4b1714af69e'),
 ('unc',1.0,7823,'1f30bb8b6b594026bd8f6a818398539e89a0d238119ec64770d9626ba3685252','2ffea98c4482d44d14c294881dc3fb03a69fe077fb823aad931494c244f91cb0'),
 ('stack3',1.25,7825,'ba0ebcbef1a4f0baa46528b2766943ffac07036c6524fe4d6bebb651763091fb','71a148a64c65855f1d067af64b136eb0c7bc30e37dad2629e26663bf2cabbf57'),
 ('stack2',1.25,7806,'59bd622175605471119da647339554f6ffe6fa85878b56dddcc1be8524104d32','4fe3cbe9758271073788016b4e696dda4c4493703e35d2617b4c0fe9b0feb176'),
 ('stack',1.25,7810,'cb5a01448a571ceeb29f402c07df370e33220883732d4e9e2d39475cb8ad139b','bbffb5633b6e797b85f555853a12f1f380d0c4192e3ae4a7747127f5c95ceab2')]
full = {}; qa = []
for k, lam, size, hzip, hcsv in targets:
    if k not in full:
        z = weights[k]; base = np.zeros(322); tot=0
        for n,w in zip(z['names'],z['w']):
            if (abs(w) if k=='unc' else w) <= 1e-4: continue
            base += w*full_column(str(n)); tot += w
        if k != 'unc': base /= tot
        full[k] = base
    tag = '%s_s%03d_k175'%(k,int(lam*100))
    p = R/'DELIVER_22'/('%s_greedy'%k)/('求放过_%s_bf_tap_predict_round2.zip'%tag)
    zb = read(p)
    with zipfile.ZipFile(io.BytesIO(zb)) as z:
        zn = z.namelist(); inner = z.read('result.csv'); crc = z.testzip()
    rows = csv_data(inner); ids = [r['sample_id'] for r in rows]
    ti = np.array([float(r['pred_tap_time_len']) for r in rows]); ir=np.array([float(r['pred_tap_iron']) for r in rows])
    q = fullT2 + lam*(full[k]-fullT2); q -= q.mean()-fullT2.mean()
    buffer=io.StringIO(); buffer.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
    for sid,i,t in zip(t2ids,iron175,q): buffer.write('%s,%.10f,%.10f\n'%(sid,i,t))
    qa.append({'tag':tag,'path':str(p),'size':len(zb),'zip_sha256':hashlib.sha256(zb).hexdigest(),
               'csv_sha256':hashlib.sha256(inner).hexdigest(),'size_matches':len(zb)==size,
               'zip_hash_matches':hashlib.sha256(zb).hexdigest()==hzip,'csv_hash_matches':hashlib.sha256(inner).hexdigest()==hcsv,
               'only_result_csv':zn==['result.csv'],'crc_ok':crc is None,'rows':len(rows),'unique_ids':len(set(ids)),
               'id_order_matches_test':ids==testids,'id_order_matches_T2':ids==t2ids,'finite_positive':bool(np.isfinite(ti).all() and np.isfinite(ir).all() and (ti>0).all() and (ir>0).all()),
               'CSV_reassembled_byte_exact':buffer.getvalue().encode('utf-8')==inner,
               'time_reassembly_max_error':float(np.max(np.abs(ti-q))),'iron_k175_max_error':float(np.max(np.abs(ir-iron175))),
               'time_mean_diff_T2':float(ti.mean()-fullT2.mean()),'mean_abs_time_change_T2':float(np.abs(ti-fullT2).mean())})

cross = {}
z = npz(R/'research/unc_audit.npz')
for mode,W,splits in [('30parts',z['w30'],parts),('origfold3',z['w3'],[(fc[sub]==i,fc[sub]!=i) for i in range(3)])]:
    bylam={str(l):[] for l in (1.,1.25)}
    for w,(va,tr) in zip(W,splits):
        btr=A[tr]@w; bva=A[va]@w; shift=float((btr-T2[tr]).mean())
        for lam in (1.,1.25):
            p=T2[va]+lam*((bva-shift)-T2[va]); bylam[str(lam)].append(float((np.abs(yb[va]-p)-np.abs(yb[va]-T2[va])).mean()))
    cross['unc_'+mode]={'metrics':{k:stat(v) for k,v in bylam.items()},'mean_L1':float(np.abs(W).sum(1).mean()),'note':'Recomputed from saved unconstrained-refit weights; does not validate the unknown original UNC optimiser.'}
z=npz(R/'research/stack2_audit.npz')
cross['stack2_saved_audit']={k:stat(z[k]) for k in ('honest30','honest30_l125','honest3','honest3_l125')}
z=npz(R/'research/stack3_honest_nov18.npz')
cross['stack3_saved_subset_audit']={k:stat(v) for k,v in z.items()}
pair={}
for a,b in [('stack2','stack3'),('stack','stack2')]:
    qa0=fullT2+1.25*(full[a]-fullT2);qa0-=qa0.mean()-fullT2.mean()
    qb0=fullT2+1.25*(full[b]-fullT2);qb0-=qb0.mean()-fullT2.mean()
    pair[a+'_vs_'+b]={'mean_abs_seconds':float(np.abs(qa0-qb0).mean()),'max_abs_seconds':float(np.abs(qa0-qb0).max())}
for file in ('build_unc.py','build_stack2.py','stack_full.py','stack_full2.py','stack_full3.py','verified_eval.py','audit_unc.py','train_rnd.py','train_cfg.py'):
    read(R/'driver'/file)
report={'scope':'User-authorized read-only audit of five DeepSeek artifacts; no training/upload/process changes.',
        'train_rows':len(train),'development_rows':len(sub),'mean_development_time_seconds':float(yb.mean()),
        'partition_design':{'base_dev_fold_sizes':{f:len(valid[f]) for f in F},'repetitions':6,'folds_each':5,'total':30,'each_row_validation_count':6,'holdout_size':int(parts[0][0].sum()),'not_30_independent_experiments':True},
        'matrix_rebuild':{'shape':list(A.shape),'names_count':len(names),'max_A_error':float(np.abs(A-savedA['A']).max()),'max_y_error':float(np.abs(yb-savedA['yb']).max()),'max_T2_error':float(np.abs(T2-savedA['T2']).max()),'baseline_MAE':float(np.abs(yb-T2).mean())},
        'weight_metrics':metrics,'artifact_QA':qa,'saved_audit_recomputation':cross,'candidate_similarity':pair,
        'limitations':['Did not retrain the base networks or verify every historical checkpoint provenance.','UNC original weight-fit objective and original fit source not established. Saved audit reruns change objective/constraints.','Meta-layer held-outs are not new end-to-end nested validation; base-model and component-selection history are reused.','Iron local improvement and projected official scores are not validated.','Mean centering uses the full 322-row prediction batch; no hidden test labels were loaded.'],
        'source_sha256':SOURCES}
dest=OUT/'AUDIT_REPORT.json';dest.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:report[k] for k in ('matrix_rebuild','weight_metrics','artifact_QA','saved_audit_recomputation','candidate_similarity')},ensure_ascii=False))
print('REPORT',dest,flush=True)
