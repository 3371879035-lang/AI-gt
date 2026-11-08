"""Collect the actual per-package execution records and compare them to C17."""
from pathlib import Path
import json,hashlib
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent
TARGET='20538b13283b029b2cb4d0a8733de88e9a8aff7c89cbb3ae27197f9baca73164'
goldpath=Path('D:/AI钢铁/round17_research_predictions (1).csv')
assert hashlib.sha256(goldpath.read_bytes()).hexdigest()==TARGET
gold=pd.read_csv(goldpath)
rows=[]
package_map=json.loads((ROOT/'package_map.json').read_text(encoding='utf-8'))
package_map.update({'R02':'semifinal_solution (1) (1).zip','R03':'semifinal_solution (2).zip','R04':'semifinal_solution_round4.zip','R05':'round5_research_checkpoint (1).zip','extra_independent_v1':'independent_candidate_v1 (1).zip','extra_independent_v2':'independent_candidate_v2.zip','extra_derived_softplus':'derived_source_softplus_v1 (1).zip'})

def add(tag,candidate,phases,kind):
    row=dict(version=tag,candidate=candidate,kind=kind,phases=phases,source_archive=package_map[tag])
    row['new_model_reload_bytes_equal']=None
    for fit_name,reload_name in [('retrained','retrained_replay'),('train','retrained_replay'),('refit_correction','refit_replay')]:
        if fit_name in phases and reload_name in phases:
            a,b=phases[fit_name],phases[reload_name]
            pa=Path(a['actual'] if kind=='early' else a['csv'] if kind=='component' else a['path'])
            pb=Path(b['actual'] if kind=='early' else b['csv'] if kind=='component' else b['path'])
            row['new_model_reload_bytes_equal']=pa.read_bytes()==pb.read_bytes()
    chosen=next((name for name in ['replay','retrained_replay','train','retrained'] if name in phases),None)
    if chosen:
        record=phases[chosen]
        path=Path(record['actual'] if kind=='early' else record['csv'] if kind=='component' else record['path'])
        data=pd.read_csv(path);assert data.sample_id.tolist()==gold.sample_id.tolist()
        delta=np.abs(data.iloc[:,1:].to_numpy()-gold.iloc[:,1:].to_numpy())
        row['comparison_to_C17']=dict(phase=chosen,file=str(path),mean_abs_difference=delta.mean(0).tolist(),max_abs_difference=delta.max(0).tolist(),numeric_exact=bool(np.array_equal(data.iloc[:,1:].to_numpy(),gold.iloc[:,1:].to_numpy())),csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    rows.append(row)

early=json.loads((ROOT/'early_results.json').read_text(encoding='utf-8'))
for result in early:
    if result['round']=='R01':continue
    for candidate,phases in result['candidates'].items():add(result['round'],candidate,phases,'early')
for tag in ['R05','R06','R07','R08']:
    p=ROOT/tag/'reproduction.json'
    if p.exists():add(tag,'main',json.loads(p.read_text(encoding='utf-8'))['phases'],'component')
for tag in ['R09A','R09B','R10A','R10B','R12A','R12B','R13','R14A','R14B','R15A','R15B','R16A','R16B','R17A','R17B','R18','extra_independent_v1','extra_independent_v2','extra_derived_softplus']:
    p=ROOT/tag/'reproduction.json'
    if not p.exists():continue
    result=json.loads(p.read_text(encoding='utf-8'))
    for candidate,phases in result['comparisons'].items():
        add(tag,candidate,phases,'cli')
        rows[-1]['original_command_exit_codes']={x['phase']:x['exit_code'] for x in result['commands']}
        rows[-1]['strict_byte_assertion_failures']=result.get('strict_byte_assertion_failures',[])
        if tag=='R10B':rows[-1]['additional_full_raw_data_refit']=json.loads((ROOT/'R10B/full_retraining.json').read_text(encoding='utf-8'))

special_rounds=dict(R00=dict(scope='Official V2 baseline executed, not an archived custom Round0 model',prediction_file=str(ROOT/'R00/retrained/result.csv'),local_80_20_validation_score=95.5275),R01=early[0],R11=dict(verification_exit_codes=json.loads((ROOT/'R11/verification_exit.json').read_text(encoding='utf-8')),score_recalculation=json.loads((ROOT/'R11/saved_score_recalculation.json').read_text(encoding='utf-8')),gp_verification_log=str(ROOT/'R11/verify.log'),certificate_verification_log=str(ROOT/'R11_certificate/verify.log')))
summary=dict(target_csv=str(goldpath),target_sha256=TARGET,rows=rows,special_rounds=special_rounds,exact_C17_replay_matches=[r['version'] for r in rows if r.get('comparison_to_C17',{}).get('numeric_exact')],C17_reproduced=False,C17_status='Correct prediction CSV and parent R16 identified; matching grouped-lattice/curvature/cubic model source and fitted checkpoint remain absent from available files.',scope='Retained models replayed and refitted; no platform submission or new hidden-test score. Saved-model replay and raw-data refitting are separately recorded. These results do not certify missing C17. Full historical cross-validation searches were not rerun.')
(ROOT/'reproduction_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

lines=['Round 0—18 逐版复现对照','',
 '先看结论：0—18主版本和同号不同分支已逐个执行可用原入口。这里分别记录旧模型重载、按原训练入口重训、重训模型再重载。未重新运行全部历史搜索和全部交叉验证。',
 '96.5566的正确C17尚未复现：已锁定原预测CSV和正确R16前驱，但可用两类R17模型均属于其他分支。不能将它们标成96.5566模型。',
 'R00：运行官方 baseline.py，重新训练并生成548条预测；固定80/20本地验证95.5275。无原始参考预测可对照。',
 'R01：使用R02包保留的第一版实现重训，与原R02模型中第一版子模型相比，最大差4.32e-12吨/5.69e-13分钟；重载新模型完全一致。无独立R01原始CSV。',
 'R11：24项保存分数重算一致；一个GP验证折从头重训最大差3.862e-10；12份有理数证书验算通过。未声称重训全部24个外折。',
 'R17特别说明：R17A=189,706,670字节包，版本amplitude_posterior_additive_response；R17B=116,594,217字节包，版本training_selected_shared_time。二者都不是目标grouped_lattice_curvature_cubic。',
 '两个116MB包的model17.joblib哈希相同；(1).zip额外混入正确C17预测CSV，但其模型仍生成另一个分支的7efb6d8b...预测。',
 '正确R16前驱为round16_research_checkpoint.zip（本目录R16A）。C17与其预测的平均差和原报告相符至约1e-12。',
 '', '分支与原始文件对应：']
for row in rows:lines.append(f"{row['version']}/{row['candidate']}\t{row['source_archive']}")
lines += [
 '', '新训练模型自身重载（与新训练输出对比，而不是与历史CSV对比）：']
for row in rows:lines.append(f"{row['version']}/{row['candidate']}\t{row['new_model_reload_bytes_equal'] if row['new_model_reload_bytes_equal'] is not None else '未单列完整模型重载；参见该包原入口范围'}")
lines += [
 '', '数值差的单位：铁量为吨，时长为分钟。True表示统一LF换行后的CSV字节一致。',
 '以下所有最大差与True/False均以历史原CSV为参照；新模型自身重载是否一致见上一表。',
 '版本\t分支\t阶段\t最大差(铁量,时长)\t原CSV字节一致']
for row in rows:
    if row.get('strict_byte_assertion_failures'):
        lines.append(f"{row['version']} 原入口逐字节断言失败阶段：{row['strict_byte_assertion_failures']}；原始退出码见对应reproduction.json，失败日志保留。")
    for phase,record in row['phases'].items():
        lines.append(f"{row['version']}\t{row['candidate']}\t{phase}\t{record['max_abs_difference']}\t{record['bytes_equal']}")
lines+=['','与96.5566原始C17预测的对照（仅检查身份，不推断准确率）：','版本\t分支\t平均绝对差(铁量,时长)\t最大绝对差(铁量,时长)\t数值完全一致']
for row in rows:
    q=row.get('comparison_to_C17')
    if q:lines.append(f"{row['version']}\t{row['candidate']}\t{q['mean_abs_difference']}\t{q['max_abs_difference']}\t{q['numeric_exact']}")
lines+=['','范围说明：R09/R10/R12/R14—R17存在不同研究分支，分别记录。R10B原入口复用基础模型；额外完整重训见R10B/full_retraining.json。R12A和R13的replay会重建未打包的基础模型，并非完整模型纯重载。部分后期包按原配方复用随包内校准数组。','R09B原训练包含MIP限时求解；其冷启动差异不能直接归为浮点尾差。','R17B原train在已生成新模型和CSV后，因为新拟合R16未逐字节等于旧R16而断言失败；后续独立重载与新输出相同。这里保留失败，不标成原命令完全通过。','R18旧模型在当前环境重载未复现其历史CSV：最大差约0.019369吨/1.267e-7分钟；新模型自身重载一致。不能把这一项写成旧预测逐字节复现。','未把复现运行成功解释为新的平台成绩；正确C17必须单独与目标哈希和预测核对。','原ZIP保持不变。仅在独立工作目录执行；为Windows输出设置LF换行，未修改模型公式或原入口断言。']
lines += ['', '其余研究资料的处理范围：bagging_research_round4、finite_grammar_mip_experiment、input_interface_structural_experiment、nuisance_integration_research_cycle，以及两个astra研究包均已检视。它们没有提供独立的新实验548条历史预测供最终模型对照；其中重复包含的基础预测归入上述分支。未重新执行这些包的全部历史搜索、置换检验或所有OOF实验。', '完整ZIP目录、重复文件对应关系见archive_inventory.json；顶层CSV与模型分支对应关系见standalone_csv_identity.json。']
(ROOT/'复现对照总表.txt').write_text('\n'.join(lines),encoding='utf-8')

# Match the user's stand-alone prediction files to supplied model outputs.
index={}
for result in early:
    for candidate,phases in result.get('candidates',{}).items():
        q=phases['replay'];index.setdefault(q['expected_sha256'],[]).append(result['round']+'/'+candidate)
for folder in ROOT.iterdir():
    if not folder.is_dir() or not folder.name.startswith('R'):continue
    for p in folder.glob('supplied_*.csv'):
        h=hashlib.sha256(p.read_bytes()).hexdigest();index.setdefault(h,[]).append(folder.name+'/'+p.stem)
file_rows=[]
for p in sorted(Path('D:/AI钢铁资料').glob('*.csv')):
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    file_rows.append(dict(file=str(p),sha256=h,is_best_C17=h==TARGET,matching_retained_model_outputs=index.get(h,[])))
(ROOT/'standalone_csv_identity.json').write_text(json.dumps(file_rows,ensure_ascii=False,indent=2),encoding='utf-8')
print('Completed comparison rows:',len(rows),'C17 numeric matches:',summary['exact_C17_replay_matches'])
