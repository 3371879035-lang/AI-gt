"""Complete CPU full-FIT training and deterministic unlabeled inference.

Prepare requires an explicit source-bound completed inner recipe; train/export
does not evaluate outer labels or select graph/depth. Two fresh processes are
required by verify. Source, recipe, model and CSV hashes remain in each build.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,hashlib,io,json,pickle,shutil,subprocess,sys,zipfile
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from rfr_model import RFRModel
ROOT=Path(__file__).resolve().parent
PYTHON=Path('D:/python/python.exe')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def arrays(path,fit):
    with np.load(path,allow_pickle=False) as d:
        required={'X','y','ids'} if fit else {'X','ids'}
        if set(d.files)!=required:raise ValueError('Unexpected full-export capsule fields')
        return {k:d[k].copy() for k in d.files}
def prepare(args):
    dest=Path(args.out).resolve()
    if not dest.is_relative_to(ROOT/'builds') or dest.exists():raise ValueError('Fresh descendant build required')
    recipe=read(args.recipe)
    if recipe['model_source_sha256']!=sha(ROOT/'rfr_model.py'):raise ValueError('Recipe source mismatch')
    if not recipe.get('source_inner_results'):raise ValueError('Completed source-bound inner evidence required')
    for source in recipe['source_inner_results']:
        if sha(source['path'])!=source['sha256']:raise ValueError('Changed inner source')
        result=read(source['path'])
        if result['stage']!='inner' or result['config']!=recipe['config']:raise ValueError('Not actual same mechanism inner source')
        curvepath=Path(source['path']).with_name('CURVES.json')
        if result.get('curves_sha256')!=sha(curvepath):raise ValueError('Changed completed inner curve evidence')
        completed={int(row['step']) for row in read(curvepath)}
        if recipe['fixed_layers'] not in completed:raise ValueError('Requested full-FIT depth was not actually completed by source inner job')
    if not isinstance(recipe['fixed_layers'],int) or recipe['fixed_layers']<0:raise ValueError('Fixed completed depth required')
    dest.mkdir(parents=True)
    for name in ('rfr_model.py','legacy_rfr.py','high_precision.py','full_export.py'):shutil.copy2(ROOT/name,dest/name)
    shutil.copy2(args.recipe,dest/'RECIPE.json')
    shutil.copy2(args.fit_data,dest/'FIT.npz');shutil.copy2(args.query_data,dest/'QUERY.npz')
    write(dest/'LOCKS.json',{name:sha(dest/name) for name in ('rfr_model.py','legacy_rfr.py','high_precision.py','full_export.py','RECIPE.json','FIT.npz','QUERY.npz')})
    print(str(dest))
def check(build):
    locks=read(build/'LOCKS.json')
    for name,digest in locks.items():
        if sha(build/name)!=digest:raise ValueError('Changed frozen export dependency: '+name)
def train(build):
    if build.resolve()!=ROOT:raise ValueError('Run the frozen build/full_export.py for training')
    check(build)
    if (build/'model.pkl').exists():raise ValueError('Full model already exists')
    fit=arrays(build/'FIT.npz',True);query=arrays(build/'QUERY.npz',False)
    if len(fit['X'])!=2754 or len(query['X'])!=322:raise ValueError('Expected official 2754 FIT / 322 unlabeled query')
    if set(fit['ids'])&set(query['ids']):raise ValueError('FIT/query ID overlap')
    cfg=read(build/'RECIPE.json')
    with threadpool_limits(1):
        model=RFRModel(cfg['config']);hist=model.fit(fit['X'],fit['y'],fixed=cfg['fixed_layers'],seed=cfg['seed'],fit_ids=fit['ids'])
    (build/'model.pkl').write_bytes(pickle.dumps(model,protocol=5));write(build/'FIT_CURVES.json',hist['curves'])
    write(build/'MODEL_LOCK.json',dict(model_sha256=sha(build/'model.pkl'),query_labels_read=False,full_fit_rows=2754,
         parent_model_dependency=False,external_weights_used=False))
def infer(build,tag):
    if build.resolve()!=ROOT:raise ValueError('Run the frozen build/full_export.py for inference')
    check(build)
    if sha(build/'model.pkl')!=read(build/'MODEL_LOCK.json')['model_sha256']:raise ValueError('Changed model')
    query=arrays(build/'QUERY.npz',False)
    with threadpool_limits(1):p=pickle.loads((build/'model.pkl').read_bytes()).predict(query['X'])
    buf=io.StringIO(newline='');w=csv.writer(buf,lineterminator='\n');w.writerow(['sample_id','pred_tap_iron','pred_tap_time_len'])
    for sid,pair in zip(query['ids'],p):w.writerow([str(sid),format(float(pair[0]),'.17g'),format(float(pair[1]),'.17g')])
    raw=buf.getvalue().encode('utf-8');csvpath=build/(tag+'.csv');csvpath.write_bytes(raw)
    zipath=build/(tag+'.zip');entry=zipfile.ZipInfo('result.csv',(1980,1,1,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(zipath,'w') as z:z.writestr(entry,raw)
    write(build/(tag+'_RECEIPT.json'),dict(rows=len(p),csv_sha256=sha(csvpath),zip_sha256=sha(zipath),zip_members=['result.csv'],query_labels_read=False))
def verify(build):
    for tag in ('fresh_a','fresh_b'):
        subprocess.run([str(PYTHON),'-X','utf8','-B',str(build/'full_export.py'),'infer','--build',str(build),'--tag',tag],check=True,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    a,b=read(build/'fresh_a_RECEIPT.json'),read(build/'fresh_b_RECEIPT.json')
    if a!=b:raise ValueError('Fresh process inference differs')
    shutil.copy2(build/'fresh_a.zip',build/'求放过_bf_tap_predict_round2.zip')
    write(build/'READY_SUBMISSION.json',dict(**a,model_sha256=sha(build/'model.pkl'),recipe_sha256=sha(build/'RECIPE.json'),
         fresh_process_exact=True,official_score_unknown=True,local_limitations='Candidate source was selected on reused local development folds; not guaranteed leaderboard gain.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','train','infer','verify'))
    p.add_argument('--out');p.add_argument('--recipe');p.add_argument('--fit-data');p.add_argument('--query-data');p.add_argument('--build');p.add_argument('--tag',default='inference');a=p.parse_args()
    if a.command=='prepare':prepare(a)
    else:{'train':train,'infer':lambda b:infer(b,a.tag),'verify':verify}[a.command](Path(a.build).resolve())
