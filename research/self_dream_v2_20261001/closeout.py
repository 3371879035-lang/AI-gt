"""Aggregate verified results; publish aggregate evidence, never row-level data."""
from pathlib import Path
from datetime import datetime
import json,hashlib,os,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
V1=ROOT.parent/'self_dream_20261001';HUMAN=ROOT.parent/'codex_function_bank_20261001'
def read(p):return json.loads(Path(p).read_text('utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def aggregate():
    for r in [V1,ROOT]:
        if (r/'DRIVER.lock').exists() or list((r/'results').glob('*/RUN.lock')):raise RuntimeError('Task still running')
        if (r/'DRIVER_FAILED.json').exists() or list((r/'results').glob('*/FAILED.json')):raise RuntimeError('Unresolved invalid run')
        for n,h in read(r/'SESSION.json')['sources'].items():
            if sha(r/n)!=h or sha(r/'snapshots/frozen'/n)!=h:raise ValueError('Frozen source mismatch')
    s1,s2,human=read(V1/'REPORT.json'),read(ROOT/'REPORT.json'),read(HUMAN/'REPORT.json')
    if len(list((V1/'results').glob('*/RESULT.json')))!=42 or len(list((ROOT/'results').glob('*/RESULT.json')))!=30 or len(human['results'])!=6:raise ValueError('Job count mismatch')
    policy_events=[];search_details=[]
    for r,rounds in [(V1,[1,2]),(ROOT,[0,1])]:
        for fold in ['dev0','dev1','dev2']:
            tree=read(r/'controllers'/f'{fold}_TREE.json')
            for i in rounds:
                d=read(r/'controllers'/f'{fold}_R{i}_DREAM.json');a=read(r/'controllers'/f'{fold}_R{i}_DECISION.json')
                policy_events.append({'version':r.name,'fold':fold,'round':i,'learned_observations':a['surrogate']['n'],
                 'pool':a['candidate_pool'],'winner':d['winner'],'retrospective_replay_gain':d['winner_objective']-d['previous_objective']})
            if r==ROOT:search_details.append({'fold':fold,'new_independent_function_trials':sum(n['graph'].get('function_bank')=='independent' and n['round']>=0 for n in tree),
                 'warm_observed_nodes':sum(n['round']<0 for n in tree),'new_observed_nodes':sum(n['round']>=0 for n in tree)})
    per_fold=[]
    for f in ['dev0','dev1','dev2']:
        final=next(r for r in s2['finals'] if r['fold']==f and r['role']=='autonomous')
        control=next(r for r in s2['finals'] if r['fold']==f and r['role']=='product_control')
        per_fold.append({'fold':f,'graph':final['graph'],'local_T2_delta':final['score_delta_vs_matched_local_T2'],
          'own_starting_product_delta':final['score_delta_vs_matched_local_T2']-control['score_delta_vs_matched_local_T2'],'selected_steps':final['selected_steps']})
    result={'status':'COMPLETED_NO_T2_REPLACEMENT','created_at':datetime.now().astimezone().isoformat(),
      'proposal_owners':['local learned policy','Codex'],'self_research':'real trained surrogate, structural graph mutation, observed-tree policy replay, feedback update and redeployment',
      'cooperation':'Codex tests independent-function primitive; next model policy composes and schedules it using nested feedback',
      'search_evaluations':60,'outer_evaluations_including_controls':18,'warm_history_not_counted_again':36,
      'autonomous_v1_T2_delta':s1['autonomous_mean_delta_vs_matched_T2'],'autonomous_v2_T2_delta':s2['autonomous_mean_delta_vs_matched_T2'],
      'v2_gain_over_own_starting_product':s2['autonomous_mean_delta_vs_matched_T2']-s2['product_control_mean_delta_vs_matched_T2'],
      'Codex_independent_product_T2_delta':human['means']['product'],'Codex_independent_attention_T2_delta':human['means']['attention'],
      'per_fold':per_fold,'policy_events':policy_events,'search_details':search_details,
      'peak_parallel_workers':max(b['peak_parallel'] for s in [s1,s2] for b in s['batches']),
      'source_snapshot_integrity_verified':True,'model_replays_exact':True,'no_external_weights_data_API_RL_or_test':True,
      'submission_created':False,'T2_untouched':True,'tasks_running':False,
      'limitations':['All outer folds are historically reused development rows; no pristine confirmation or extra-seed confirmation.',
       'No equal-budget random/static-policy control, so policy efficiency improvement is not established.',
       'Prefix replay views are correlated views of a realized tree, not independent new worlds.',
       'The local model can compose a finite grammar; Codex supplies new primitives and code edits. It is not an open-edit source-authoring LLM.',
       'Noise/cost diagnostics and parent-specific failure memory are implemented; full paper selection/calibration/pruner is not reproduced.',
       'R1 global edit blacklist narrowed valid exploration; actual model scores remain valid, but its search restriction was corrected in v2.'],
      'next_hypothesis_not_run':'Use a genuinely FIT-local T2 recipe as an anchor inside nested search, then test conditional function residuals. Never use a full-data checkpoint or parent predictions trained on nested queries.'}
    write(ROOT/'JOINT_REPORT.json',result)
    text=f'''本地模型与Codex双线研究记录（2026-10-01）

完成：本地策略模型训练后选结构、真实执行、读取反馈、历史树回放与重新部署。
V1完成三批；Codex并行设计独立参数函数库；V2在原内部反馈上延续两批，将该组件交给模型自动组合，并修正过宽的失败记忆。
全程仅官方训练数据；不读取比赛test，不使用外部权重/数据/收费API，不使用RL，不上传比赛。
每折策略只看到 original selection_train 中再划分的FIT/search数据。原 selection_valid 和 outer 指标在架构冻结后才由final worker读取。策略接口没有它们的指标。

60次内部搜索评估；18次外层评估（包含对照与Codex线路）。V2导入的36条真实内部历史不重复计数。
最多同时 {result['peak_parallel_workers']} 个训练worker；按照实时CPU与可用内存调节，每个worker限制CPU线程。
比较对象均为同一分区的canonical_fixed_T2_seven_network_v1；Iron保持其本地父输出，替换Time，因此下列综合分变化仅来自Time。

V1自动策略相对本地T2：{result['autonomous_v1_T2_delta']:+.6f} 分。
V2自动策略相对本地T2：{result['autonomous_v2_T2_delta']:+.6f} 分。
V2自动策略相对自身起始Product对照：{result['v2_gain_over_own_starting_product']:+.6f} 分（三折均正）。
Codex独立函数库Product：{result['Codex_independent_product_T2_delta']:+.6f} 分。
Codex独立函数库Attention：{result['Codex_independent_attention_T2_delta']:+.6f} 分。

没有超过T2，不生成比赛提交包，不替换部署版本。
本地策略真实学到了结构评分系数，选择了新组合；例如dev1自动选择了Codex提供的独立函数库。开发流程闭环已实现，搜索效率或官方成绩提升尚未成立。
最新版13项核心隔离/回放/反馈干预测试及独立函数库2项测试通过。每个真实worker模型保存加载逐值相同。旧脚本、已有模型和提交件未修改。

重要限制：
1. 历史开发分区多次使用，不能称为全新独立验证；本轮未使用历史确认集，也没有额外种子确认。
2. 没有等预算随机搜索/固定策略实验，不能把相对起点的增益全部归因于Dream-RSI。
3. 本地模型操作有限结构语法，不能任意编写新源码；开放代码与组件扩展由Codex承担。因此不是完整论文复现。
4. 回放只揭示已发生节点，未见分支的surrogate输出只是估计；回放收益是历史上的优化，没有独立meta-policy验证。
5. 失败记忆现在按“父结构+具体改法”约束，保留同一组件在不同结构中的探索。噪声/成本记录仅是诊断，完整RRSI验收与剪枝流程尚未复现。

下一项尚未运行的假说：嵌套训练分区内冷训练T2配方，再学条件函数残差。禁止以完整数据T2模型作为验证教师。
'''
    (ROOT/'REPORT.txt').write_text(text,'utf-8')
    print(json.dumps({k:result[k] for k in ['status','search_evaluations','outer_evaluations_including_controls','autonomous_v2_T2_delta','v2_gain_over_own_starting_product','peak_parallel_workers']},indent=2),flush=True)

def git(*args,env=None,input=None):
    p=subprocess.run(['git',*args],cwd=REPO,env=env,input=input,text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode:raise RuntimeError(p.stderr)
    return p.stdout.strip()
def publish():
    record=read(ROOT/'JOINT_REPORT.json')
    if record['tasks_running']:raise RuntimeError('Task incomplete')
    branch='codex/learned-dream-20261001';parent_branch='codex/context-dream-20261001'
    if git('ls-remote','--heads','origin',branch):raise RuntimeError('Existing publication branch; inspect before changing')
    parent=git('ls-remote','--heads','origin',parent_branch).split()[0]
    if git('rev-parse',f'refs/heads/{parent_branch}')!=parent:raise ValueError('Parent source ref differs')
    before=(git('rev-parse','HEAD'),git('branch','--show-current'),git('diff','--name-status'),git('diff','--cached','--name-status'))
    index=Path(git('rev-parse','--git-path','index'));index=index if index.is_absolute() else REPO/index;ih=sha(index)
    files=[]
    for root in [V1,ROOT,HUMAN]:
        files+=list(root.glob('*.py'))+list((root/'snapshots/frozen').glob('*.py'))
        files+=list((root/'controllers').glob('*.json'))
        for n in ['SESSION.json','BASELINE_IDENTITY.json','REPORT.json','JOINT_REPORT.json','REPORT.txt','PROPOSAL.json']:
            if (root/n).exists():files.append(root/n)
    names=sorted({p.relative_to(REPO).as_posix() for p in files})
    if any('/data/' in n or '/results/' in n or n.endswith(('.pkl','.npz','.csv','.pt','.zip')) for n in names):raise ValueError('Private row-level data/model publication denied')
    alternate=ROOT/'publication.index'
    if alternate.exists():raise RuntimeError('Previous index exists')
    env=dict(os.environ,GIT_INDEX_FILE=str(alternate));git('read-tree',parent,env=env);git('add','--',*names,env=env)
    tree=git('write-tree',env=env);changed=set(git('diff-tree','--no-commit-id','--name-only','-r',parent,tree,env=env).splitlines())
    if not changed or not changed<=set(names):raise ValueError('Publication escapes task ownership')
    commit=git('commit-tree',tree,'-p',parent,input='Add locally learned exploration and Codex companion function-bank research\n\nTrain fold-local structural surrogates, evolve bounded search policies through observed-tree replay, and redeploy after real feedback. Add independently parameterized function banks and correct parent-specific failure memory. Record all-negative comparisons against matching T2, source isolation and exact model replay. Publish aggregate evidence and code only.\n')
    git('update-ref',f'refs/heads/{branch}',commit);git('push','origin',f'refs/heads/{branch}:refs/heads/{branch}')
    if git('ls-remote','--heads','origin',branch).split()[0]!=commit:raise RuntimeError('Remote not verified')
    after=(git('rev-parse','HEAD'),git('branch','--show-current'),git('diff','--name-status'),git('diff','--cached','--name-status'))
    if before!=after or sha(index)!=ih:raise RuntimeError('Main checkout or index changed')
    write(ROOT/'GITHUB_RECORD.json',{'branch':branch,'commit':commit,'remote_verified':True,'main_checkout_and_index_preserved':True,
       'new_files_only_task_owned':True,'no_raw_data_row_predictions_or_function_bank_models_published':True,'published_files':names})
    alternate.unlink();print(json.dumps({'branch':branch,'commit':commit,'remote_verified':True},indent=2))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--publish',action='store_true');a=p.parse_args();aggregate()
    if a.publish:publish()
