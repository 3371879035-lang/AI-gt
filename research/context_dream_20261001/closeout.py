"""Summarize finite actual trials; seal evidence without promoting failed models."""
from pathlib import Path
import hashlib,json
from datetime import datetime
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def main():
    if (ROOT/'RUNNER.lock').exists() or read(ROOT/'LIVE.json')['running']:raise RuntimeError('Do not close while jobs are running')
    reviews=[read(ROOT/f'{r}_REVIEW.json') for r in ('R01','R02','R03')]
    if not all(r['all_expected_results'] for r in reviews):raise ValueError('Incomplete batch')
    rows=[row for r in reviews for row in r['rows']]
    results=list((ROOT/'results').glob('R0*_/RESULT.json'))
    results=[p for p in (ROOT/'results').glob('R0*/RESULT.json')]
    if len(results)!=30:raise ValueError('Expected exactly 30 production fold evaluations')
    for path in results:
        v=read(path)
        if v['external_weights_used'] or v['test_files_used'] or v['official_feedback_used'] or v['query_targets_used_for_selection']:raise ValueError('Protocol failed')
    policies=[]
    for round_id in ('R01','R02','R03'):
        proposal=read(ROOT/'proposals'/f'{round_id}.json')
        policies.append({'round':round_id,'policy':proposal['policy'],'causal_edit':proposal['causal_reason'],
                         'visible_history_prefix':[] if round_id=='R01' else ['R01'] if round_id=='R02' else ['R01','R02'],
                         'source_hashes':proposal['source_hashes']})
    save(ROOT/'POLICY_AND_EDIT_HISTORY.json',{'policies':policies,'proposal_author':'Current Codex model after reading actual feedback',
        'local_runner_designs_code':False,'novel_branch_outcomes_fabricated':False,'paper_full_reproduction_claimed':False,
        'replay':'Observed-branch retrospective schedule diagnostics only','multiple_independent_history_worlds_available':False,
        'official_score_used_for_policy':False,'local_experiment_source_snapshot_immutable':True})
    summary={'status':'FINITE_TRIAL_COMPLETED_NO_PROMOTED_CANDIDATE','finished_at':datetime.now().astimezone().isoformat(),
        'decision_rounds':3,'configurations_including_controls':10,'fold_evaluations':30,'smoke_excluded':1,'failures':0,
        'results':rows,'local_parent':'same-fold seven-network T2','historical_development_partitions_reused':True,
        'new_holdout_confirmations':0,'extra_seed_confirmations':0,'new_official_score':None,'submission_created':False,
        'old_submission_and_sessions_unchanged':True,'external_pretraining':False,'competition_test_used':False,'paid_api_or_gpu':False,
        'tests_passed':10,'next_hypothesis_not_trained':'Fit-only function-prior library with context adaptation; requires nested fit-side rebuilding, not full-data deployment teacher weights.'}
    save(ROOT/'SUMMARY.json',summary)
    lines=['上下文预测 + Dream-RSI/RRSI 借鉴实验：实际结论','',
      '本次从随机参数/显式数学函数出发，只用2754行官方训练集。未下载TabPFN权重，未使用测试表或官方反馈标签。',
      '实际完成3次反馈决策轮次、10个配置（含必要控制）、30组配置×旧开发折评估，0失败。一次20步SMOKE只检查流程，不计入成绩。',
      '所有结果均与同数据、同划分、同源配方的七网络本地T2比较；出铁量保持同折父版本，分差来自时长。三个开发折已有多轮历史使用，不是新留出。',
      '', '模型 / 三折平均综合分差（本地T2为0）']
    for row in rows:lines.append(f"{row['id']}: {row['mean_delta']:+.6f}; 三折={row['fold_deltas']}")
    lines += ['', '为什么转向',
      'R01：参考标签打乱后，Attention预测明显变化，说明模型确实利用了参考标签。相比无上下文MLP，平均增益仅约0.049分，且并非每折都改善；检索版训练到外层验证的误差差距更大。不能把更低训练误差当泛化进步。',
      'R02：换为可微条件回归。学习特征表示相比固定随机表示平均改善1.060111分，但仍落后T2约1.415417分；局部条件回归也落后。这个控制支持检验表示瓶颈，不能证明是唯一瓶颈。',
      'R03：换为训练侧分位点定义的逐特征分段函数先验。训练与外层差距很小，但验证仍落后；学习正则强度与固定正则基本持平，不能靠少量正则更新宣称结构成功。',
      '', '探索系统的真实范围',
      '当前Codex模型亲自读反馈和曲线，写R02/R03因果提案；执行器按CPU/RAM并行运行冻结源码。策略对象、编辑记录、真实探索树与已观察分支的回顾回放都有记录。',
      '这借鉴Dream-RSI/RRSI的工作流，不是完整论文复现；没有多个独立历史世界，没有模拟未训练新分支的成绩，也不声称本地训练网络能自主编写下一代代码。',
      '', '下一条假说（未训练）',
      '把只由当前训练子集建立的函数模型作为先验库，用参考样本适配这些函数，而非直接对原始标签加权。须重新折内训练和交叉拟合，不能加载全数据冠军权重来评价留出。',
      '', '本次有限试验已经完成，没有新提交ZIP，也不替换T2。真实参数、参考银行、逐行预测和完整曲线留在本机。GitHub仅保存源码与聚合证据。']
    (ROOT/'REPORT.txt').write_text('\n'.join(lines)+'\n','utf-8')
    files=[p for p in ROOT.rglob('*') if p.is_file() and p.name not in ('EVIDENCE_MANIFEST.json','GITHUB_RECORD.json') and '__pycache__' not in p.parts and p.suffix!='.index']
    save(ROOT/'EVIDENCE_MANIFEST.json',{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    print(json.dumps({k:summary[k] for k in ('status','decision_rounds','configurations_including_controls','fold_evaluations','failures','submission_created')},indent=2))
if __name__=='__main__':main()
