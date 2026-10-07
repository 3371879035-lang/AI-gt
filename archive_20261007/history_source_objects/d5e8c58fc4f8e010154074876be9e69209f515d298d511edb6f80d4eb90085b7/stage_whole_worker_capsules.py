"""Stage one hash-bound private source plan; no model calls or process launch.

Reuse only explicitly named files in this task's old remote phase. Every copy
is hash checked before and after; local-only metric metadata is forbidden.
"""
import argparse, contextlib, hashlib, importlib.util, io, json, shlex, sys
from pathlib import Path, PurePosixPath

BASE = Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
OLD = BASE.parent / 'feature_contrastive_v1'
OLDREMOTE = PurePosixPath('/home/ubuntu/ai_gt_gpu_20261003/feature_contrastive_v1_research_v1')
REMOTE_HELPER = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\remote.py')
REMOTE_SHA = '65031b1cdadfdf43fbee092c83b20cbef3579c490bbe9ff6f37b9b4562804bf2'
PYTHON = '/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
MIRROR = OLD / 'controller_v1/runtime_research_d13b0266d6154b1c8ba590b6c1661970/mirror'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok, message):
    if not ok: raise ValueError(message)
def read(p, h):
    p = Path(p); require(p.is_absolute() and p.is_file() and not p.is_symlink() and sha(p) == h, 'Exact local file: '+str(p))
    return json.loads(p.read_text('utf-8-sig'))
def put(p, value):
    require(not p.exists(), 'Preserve prior receipt')
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    return {'path':str(p), 'sha256':sha(p)}

def main():
    a = argparse.ArgumentParser(); a.add_argument('--plan', required=True); a.add_argument('--plan-sha256', required=True)
    a.add_argument('--assembly', required=True); a.add_argument('--assembly-sha256', required=True); a.add_argument('--output-dir', required=True)
    args = a.parse_args(); require(sys.flags.utf8_mode and sys.flags.dont_write_bytecode, 'Dpython utf8 -B')
    plan = read(args.plan,args.plan_sha256); assembly = read(args.assembly,args.assembly_sha256)
    root = PurePosixPath(plan['remote_root']); require(root.is_absolute() and '..' not in root.parts and 'warm_adaptation' in root.name, 'New own warm root')
    out=Path(args.output_dir); require(out.is_absolute() and out.resolve().is_relative_to(BASE.resolve()) and not out.exists(), 'Private new receipt directory')
    out.mkdir(parents=True, exist_ok=False)
    known={}
    for key,parent in assembly['parent_bindings'].items():
        scope=key.split('__')[0]
        for name,ref in [('features.pt', {'path':str(OLDREMOTE/'stage_capsules'/scope/'head/features.pt'),'sha256':assembly['scopes'][scope]['FIT_features_sha256']}),
                         ('targets.pt', {'path':str(OLDREMOTE/'stage_capsules'/scope/'head/targets.pt'),'sha256':assembly['scopes'][scope]['FIT_targets_sha256']}),
                         ('query.pt', {'path':str(OLDREMOTE/'stage_capsules'/scope/'head/query.pt'),'sha256':assembly['scopes'][scope]['query_features_sha256']})]:
            known.setdefault(ref['sha256'],ref['path'])
        for field in ('checkpoint','result','saved_audit'):
            ref=parent[field]; p=Path(ref['path']); require(p.resolve().is_relative_to(MIRROR.resolve()), 'Own old mirror parent only')
            known.setdefault(ref['sha256'],str(OLDREMOTE.joinpath(*p.relative_to(MIRROR).parts)))
        parent_result=read(parent['result']['path'],parent['result']['sha256'])
        ref=parent_result['prediction']; p=PurePosixPath(ref['path']); require(p.is_relative_to(OLDREMOTE), 'Own old parent prediction')
        known.setdefault(ref['sha256'],str(p))
    require(sha(REMOTE_HELPER)==REMOTE_SHA,'Pinned SSH helper')
    spec=importlib.util.spec_from_file_location('root_pinned_warm_stage_remote',REMOTE_HELPER); remote=importlib.util.module_from_spec(spec); spec.loader.exec_module(remote)
    copies=[]; uploads=[]
    for destination,ref in plan['files'].items():
        dst=PurePosixPath(destination); src=Path(ref['path'])
        require(dst.is_absolute() and '..' not in dst.parts and dst.is_relative_to(root),'Destination outside own phase')
        require(src.resolve().is_relative_to(Path(r'D:\AI+钢铁').resolve()) and 'metric_only' not in src.parts and 'LOCAL_ONLY' not in src.name, 'No truth/metric transfer')
        require(src.is_file() and not src.is_symlink() and sha(src)==ref['sha256'],'Local source plan changed')
        if ref['sha256'] in known:
            copies.append({'source':known[ref['sha256']], 'destination':destination,'sha256':ref['sha256']})
        else:
            uploads.append({'source':str(src),'destination':destination,'sha256':ref['sha256']})
            known[ref['sha256']]=destination
    # Copy original data first; source duplicates that refer to future uploads
    # are handled only after those uploads have been physically verified.
    initial=[r for r in copies if PurePosixPath(r['source']).is_relative_to(OLDREMOTE)]
    later=[r for r in copies if r not in initial]
    stage_plan={'schema':'root_private_whole_worker_staging_plan_v1','input_plan_sha256':args.plan_sha256,'assembly_sha256':args.assembly_sha256,
                'remote_root':str(root),'initial_server_copies':initial,'uploads':uploads,'later_server_copies':later,
                'model_calls':0,'optimizer_updates':0,'query_truth_reads':0,'scientific_launches':0}
    put(out/'EXACT_STAGING_PLAN.json',stage_plan)
    def call(script):
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream): raw=remote.run(shlex.join([PYTHON,'-X','utf8','-B','-']),script=script,timeout=60)
        return json.loads(raw.decode('utf-8'))
    def copy_rows(rows):
        return call("import hashlib,json,shutil\nfrom pathlib import Path\nrows="+repr(rows)+"\nchecked=[]\nfor r in rows:\n s=Path(r['source']); d=Path(r['destination']); h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()\n assert s.is_file() and not s.is_symlink() and h(s)==r['sha256']\n d.parent.mkdir(parents=True,exist_ok=True)\n if d.exists(): assert d.is_file() and not d.is_symlink() and h(d)==r['sha256']\n else: shutil.copyfile(s,d)\n assert h(d)==r['sha256']\n checked.append(r)\nprint(json.dumps(checked))\n")
    checked_initial=copy_rows(initial)
    call("import json\nfrom pathlib import Path\nrows="+repr(uploads)+"\nfor r in rows:\n p=Path(r['destination']); assert not p.exists(),'No upload overwrite'\n p.parent.mkdir(parents=True,exist_ok=True)\nprint(json.dumps({'ready':True,'count':len(rows)}))\n")
    for row in uploads:
        with contextlib.redirect_stdout(io.StringIO()): remote.upload(row['source'],row['destination'])
    checked_later=copy_rows(later)
    allrows=[{'destination':d,'sha256':r['sha256']} for d,r in plan['files'].items()]
    final=call("import hashlib,json\nfrom pathlib import Path\nrows="+repr(allrows)+"\nfor r in rows:\n p=Path(r['destination']); assert p.is_file() and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']\nprint(json.dumps({'all_files_hash_exact':True,'count':len(rows)}))\n")
    receipt={'schema':'root_private_whole_worker_staging_receipt_v1','passed':True,'plan_sha256':sha(out/'EXACT_STAGING_PLAN.json'),
             'server_copied_files':len(checked_initial)+len(checked_later),'uploaded_files':len(uploads),'final':final,
             'model_calls':0,'optimizer_updates':0,'scientific_launches':0,'query_truth_transferred':False}
    print(json.dumps(put(out/'RECEIPT.json',receipt),ensure_ascii=False))

if __name__=='__main__': main()
