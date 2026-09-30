from pathlib import Path
import subprocess, os, json
r=Path(r'D:\AI+钢铁\research\overnight_20260930'); repo=r.parents[1]
files=list(r.glob('*.py'))+list((r/'tests').glob('*.py'))+list((r/'canonical_source').rglob('*.py'))+list((r/'canonical_source').rglob('*.json'))
files += [r/n for n in ('SETTINGS.json','SUPERVISOR.txt','REVIEW_B017.json','REVIEW_B016_CANONICAL_PARENT.json','POLICY_EDIT_B017.json','B017_PROTOCOL_ERROR.json','FINAL_REPORT_20260930.json')]
files += [r/'compliance'/n for n in ('COMPLIANCE_GATES.json','PARENT_IDENTITY_AUDIT.json')]
configs=[]
for p in sorted((r/'jobs').glob('B017*.json')):
 j=json.loads(p.read_text('utf-8'));configs.append({k:j[k] for k in ('job_id','config','source_hash') if k in j})
configfile=r/'B017_CONFIGS_AGGREGATE.json';configfile.write_text(json.dumps(configs,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');files.append(configfile)
assert all(p.is_file() and p.suffix in ('.py','.txt','.json') for p in files)
index=r/'github_closeout.index'; env=os.environ.copy();env['GIT_INDEX_FILE']=str(index)
def git(*a,input=None):
 q=subprocess.run(['git',*a],cwd=repo,env=env,input=input,text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 if q.returncode:raise RuntimeError(q.stderr)
 return q.stdout.strip()
head=git('rev-parse','HEAD');git('read-tree',head)
git('add','--',*[p.relative_to(repo).as_posix() for p in files])
changed=git('diff','--cached','--name-only',head).splitlines()
assert changed and all('/data/' not in x and '/artifacts/' not in x and '/final_candidates/' not in x and x.endswith(('.py','.json','.txt')) for x in changed)
tree=git('write-tree');commit=git('commit-tree',tree,'-p',head,input='research: restore canonical T2 comparisons and archive B017 closeout\n\nSource and aggregate evidence only. Experimental candidate confirmation is slightly negative; official data provenance remains pending.\n')
branch='codex/overnight-20260930-canonical';git('update-ref','refs/heads/'+branch,commit,'0'*40)
git('push','origin','refs/heads/'+branch+':refs/heads/'+branch)
remote=git('ls-remote','--heads','origin',branch).split()[0];assert remote==commit
save={'branch':branch,'commit':commit,'remote_verified':True,'files_changed':len(changed),'base':head,'raw_data_or_models_added':False,'working_tree_index_untouched':True}
(r/'GITHUB_SAVE.json').write_text(json.dumps(save,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(save,ensure_ascii=False))