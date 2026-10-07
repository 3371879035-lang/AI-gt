from pathlib import Path
import json, hashlib, datetime

OUT = Path(r'D:\AI+钢铁\research\cross_project_diagnosis_20261004\steel2')
ROOT = Path(r'D:\AI+钢铁2')
E = json.loads((OUT/'READONLY_EVIDENCE.json').read_text(encoding='utf-8'))
def ref(rel):
    p=ROOT/rel
    return dict(path=str(p),exists=p.is_file(),sha256=hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None)

extra = [
 'research/20261002_until22/snapshots/19c608ff0c59b37bfb9b/warm_sharpness.py',
 'research/20261002_until22/snapshots/19c608ff0c59b37bfb9b/sharpness.py',
 'research/20261002_until22/snapshots/19c608ff0c59b37bfb9b/experiment_worker.py',
 'research/20261002_until22/USER_REQUESTED_E235_DELIVERY.json',
 'research/20261002_until22/OFFICIAL_RECEIPTS_20261003.json',
 'research/20261003_causal_reset/releases/information_candidate/FINAL_REVIEW.json',
 'research/20261003_causal_reset/reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json',
 'research/20261003_causal_reset/reviews/PHYSICAL_COMPANION_ROOT_ENGINEERING_RESULT_REVIEW.json',
 'research/20261003_causal_reset/reviews/PHYSICAL_COMPANION_FIXED26_ROOT_ENGINEERING_RESULT_REVIEW.json',
 'research/20261003_causal_reset/reviews/THROUGHPUT_CAUSAL_AUDIT_20261004.json',
 'research/20261003_causal_reset/model_dream/frozen_physical_companion_76c9c22153a6/source.py',
 'research/20261003_causal_reset/model_dream/frozen_physical_companion_76c9c22153a6/adapter/main.py',
]
refs=E['source_refs']+[ref(r) for r in extra]
experiments=[]
for x in E['experiments']:
    ds=[r['score_delta_vs_same_local_parent'] for r in x['actual_results']]
    experiments.append(dict(experiment=x['experiment'],paired_deltas=ds,mean_delta=sum(ds)/len(ds),selected_epochs=[r['selected_settings']['epochs'] for r in x['actual_results']],source_results=x['actual_results']))

findings=[
 dict(id='F1',claim='E235 / W07 完整训练源和同折父生成链已定位；此前缺失是跨目录整合缺口，不能再说父源不存在。',confidence='source_and_metadata_verified',sources=[r['path'] for r in refs[:9]],limit='本次没有执行 Steel2 源码，没有冷重训父模型，没有推理 checkpoint。源存在不代表 GPU 移植已完成。'),
 dict(id='F2',claim='E235 初始三折小收益对训练顺序不稳，现有证据不支持稳定机制突破。',confidence='actual_paired_metrics',evidence={'initial_mean_delta':experiments[0]['mean_delta'],'order_confirmation_mean_delta':experiments[3]['mean_delta']},limit='改变 seed 同时改变训练顺序和 coupling 初始化，不能把差异唯一归因于 batch 顺序或统计噪声；不是全家族失败证明。'),
 dict(id='F3',claim='合法 OOF teacher 与部署 teacher 的 FIT 范围和输出分布不同，训练残差任务随阶段变化。',confidence='measured_origin_mismatch_not_unique_cause',evidence={'dev0_selection_fit_teacher_rows':'733/734 for 1100 rows','dev0_inner_query_teacher_rows':1100,'dev0_outer_fit_teacher_rows':'917/918 for 1376 rows','dev0_outer_query_teacher_rows':1376,'same_row_alternative_teacher_abs_change_min_A':1.14931770244,'same_row_alternative_teacher_abs_change_min_B':0.911186752984,'residual_sign_flips_A':82,'residual_sign_flips_B':16},limit='成员、预处理、校准和训练规模一起改变，不能声称纯规模因果。事后 TR-OOF B 使用其他 B 标签，不能回灌 selection。'),
 dict(id='F4',claim='冷模型不具备完整强父低阶几何时会明显欠拟合或泛化差；warm 模块另有细小不稳和过拟合，不能统称算力不足或父模型到极限。',confidence='heterogeneous_actual_results',limit='没有独立噪声地板估计，也没有证明全局最优或全部机制已充分训练。'),
 dict(id='F5',claim='一组实测中有效 FIT 计算只占少量时间，重复冷导入、准备和复核延迟是吞吐问题之一；GPU 并发不能消除这些系统延迟。',confidence='bounded_eight_pair_timing_sample',evidence={'timed_pairs':7,'reported_fit_seconds_sum':211.4281571,'median_pair_fit_seconds':5.2121693,'pairs_under_seven_seconds':5},limit='只是8近期pair中的7个有时间记录，不是整天利用率。文件时间不能完全分解等待原因。'),
 dict(id='F6',claim='physical companion 确实改善 matched detached 表示，但 dev1 固定26仍略逊强父，可保留训练组件而不能作为已获胜候选。',confidence='actual_replication',evidence={'dev0_shared_selected_inner_mae':4.9460702583,'dev0_parent_inner_mae':4.9899357689,'dev1_fixed26_shared_inner_mae':4.7213994350,'dev1_fixed26_detached_inner_mae':5.0042075258,'dev1_parent_inner_mae':4.7113169554},limit='aux 对共享梯度常占主导，不能认定加入任意 aux 必提升。全 FIT 标签归一化不等于端到端逐行独立。'),
]
proposals=[
 dict(id='P0',priority=1,title='先把真实强父完整链做成合法 GPU FIT capsule 对照',action='依原 source/hash/recipe 冷构建每个新 fold 的 W07/T2 和13个实际 FIT expert；保留校准3fold、round10、old Iron、原归一化及 target log center。worker 只收到 FIT 标签，inner/outer scorer 独立；迁移 SAM 的全部 CPU/CUDA RNG 与 optimizer 状态。',why='消除比较对象不匹配，不再用弱冷模型赢弱 control 代替赢强父。',not_a_score_claim=True),
 dict(id='P1',priority=2,title='检验 teacher-origin transport，而不是叠加更多残差模块',minimal_pair='仅在与旧 disjoint teacher / V36 等历史同构审查后：同一合法 FIT teacher 在 correction training 和 query serving 保持一致；与现有 OOF→fullFIT teacher correction 对照。保留 matched parent-only，parent规模或成员变化必须单独记录。',selection='只 own-inner 完成点选一次，冻结再 independent fold / outer；对齐 actual FIT 边界，禁止回灌事后 TR-OOF B。',limit='这个问题已有旧实验涉及；此项是补足完整 W07 因果对照的建议，不宣称新机制首次。'),
 dict(id='P2',priority=3,title='完整强父低阶几何 + 全21连续特征/类别共享表示 + 训练期 physical companion',minimal_pair='由独立提案模型先做跨项目同构审查，区分旧field bridge/attention/PC/memory。保留完整强父函数；配对新表示本身与 same-init detached/shared companion，最多一个额外监督轴；将最后完整物理 Time 输出作为训练目标，保留 SAM 正对照。',why='13 warm expert 只覆盖10个输入字段，强父成功依赖低阶几何/变换/集成；盲目冷替换丢掉这些先验，盲目叠残差则任务随 parent 世界漂移。',limit='这里描述待测试结构约束，不保证新表示有增益，也不应按菜单堆叠全部失败组件。不要把 companion 的 dev0 improvement 当 dev1 强父胜利。'),
 dict(id='P3',priority=4,title='组合之前先检验互补性',minimal_pair='选择少数机制不同且合法同FIT的模型，重建同fold OOF residual；做 crossfit 的小型 physical-L1 combiner 与最强单模型对照，再完整合法 refit。',boundary='DeepSeek 141成员本次未审查，不能假定其缓存与本fold一致；历史test预测只分歧诊断，不当监督，不由官方分反推标签或选mix。',limit='不是多堆模型或重扫系数；只有训练域独立互补与完整来源通过，才值得组合。'),
]

report={
 'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'scope':'READ_ONLY D:/AI+钢铁2; only own output directory written; no target script/import, model loading, new training, processes, or automation touched',
 'evidence_manifest':{'path':str(OUT/'READONLY_EVIDENCE.json'),'sha256':hashlib.sha256((OUT/'READONLY_EVIDENCE.json').read_bytes()).hexdigest(),'checks':E['checked'],'failures':E['failed'],'causal_reset_review_count':len(E['root_review_catalog'])},
 'findings':findings,'paired_experiments':experiments,'source_index':refs,'causal_reset_review_index':E['root_review_catalog'],
 'dependency_chain':[
  'official training ZIP -> checked dataset.npz + protocol.json -> actual fold indices',
  'canonical_source SOURCE_MANIFEST/runtime/core/v16/v17/v20y/MDV2 + product distribution recipe -> cold7 network T2 and exact original product/actual baseline',
  'w07/W07_RECIPE.json + source/distribution.py -> 13pool experts +6T2original -> 19unique W07 graph',
  'baseline_protocol raw_w07_predict -> FIT3fold mean calibration vsactualT2 -> nested selection/outer parent bundles',
  '20261002_structural_reset/prepare_inputs.py -> hashbound 13expert FIT checkpoints for selection/refit -> until22/prepare_session.py',
  'E235 jobs -> snapshots/19c608... warm_sharpness + sharpness + experiment_worker -> owninnerselected epochs -> frozen samefoldouter',
  'export_requested_e235.py + deployment_scope.py -> preselected11epochs full2754 FIT head refit with recorded initializers -> saved inference -> ZIP',
 ],
 'fit_provenance_review':{'parent_stages_checked':24,'calibration_folds_per_stage':3,'warm_experts_checked':78,'warm_experts_description':'3 development folds × selection/refit ×13 experts','canonical_manifest_files_checked':12,'checked_scope':'source/hash, declared FIT/query indices, subset exclusion and calibration coverage, frozen artifact manifest; not fresh cold execution','strict_gpu_boundary_gap':'Old E235 worker loads all2754 labels, although traced optimizer receives FIT slices only. Do not execute or upload it unchanged: physically remove all query labels from worker capsule.'},
 'formulas':{
  'W07':'raw=.35*actual_baseline+.15*mean(base7)+.5*mean(top16); fitted shift=mean(raw_oof-T2_oof) on only ownFIT 3fold; output=raw-shift',
  'E235':'Time=W07_Time+sum_j c_j*(v_theta_j-v_0_j)+FITmeanTime*Coupling(v_theta/FITmeanTime); Iron unchanged;13poolc sum=.4276785714285714; ordinary c=.03125, pool_base_260975=.05267857142857143; coupling13->32 GELU->1 last layerzero initialized and not multiplied by pool coefficients',
  'E235_loss':'mean absolute physical Time error / ownFIT meanTime; SAMradius.05; AdamW lr.0003,weight_decay0; batch128,gradientclip5; auxiliary quantile heads frozen; originaltargetlogcenters retained',
  'pool_encoding':'10fields normalized by ownFITmean/std; GELU perfield plus z_i*z_j product and trainable linear pair coordinates; perfield hidden W; additivehead/sqrt(channels); exp(clamp(logmedian_yFIT+head,-25,25))',
  'pool_original_loss':'median physicalMAE/FITmean; auxiliary_quantiles recipes add .2 normalized pinball(q=.1,.9) during original member training; E235 freezes tails and uses pooled main loss',
  'low_order_geometry':'press_balance=upper-lower; press shares upper/lower divided by abs(total)+1e-6; fuel/quality,coke/quality,coal/coke,fuel/coke,air/oxygen; thermal_gap=hotair-throat. IMQ 1/sqrt(1+.5*(z-center)^2),13FITquantilecenters .04-.96; fuel_rate×all_quality tensor terms; ridge .3 on jointlogtargets. Time PSpline17knots,cubic/binaryspoutlinear,second-difference alpha10main/1pairs.',
  'cross_target':'logIron-.35logTime and-.5logTime modeled; reconstruction uses predicted Time, not true queryTime. MDV2 teacher=exp(jointlogIron-.35jointlogTime+.35PSplineLogTime,PSplineLogTime).',
  'canonical_output':'MDV2Time=.75*V20YTime+.25*residualTime; original_product=round10(.5*MDV2Time+.25*upstream_first+.25*member1); actual_baseline=2*original_product-.5*(member0+member1); T2Time=.5*actual_baseline+.5*mean6; Iron=V20YIron',
  'physical_companion':'main=L1(parentTime+FITstd*primary,rawTime)/FITmeanTime; aux=L1(FITmedian+FITstd*auxiliary,rawTime)/FITmeanTime; both clamp>=1e-6; total=main+1*aux; aux never served; detached/shared compares aux->latent gradient; memory excludes query self, globalFIT labelnormalization still uses allFIT.'
 },
 'official_receipts':[
  {'name':'E235','score':96.5136,'status':'user reported; packagehash independentlybound; platform not queried','zip':r'D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\求放过_bf_tap_predict_round2.zip','sha256':'010e0e6acd4cf612dd646fa9c77d6196f9af3f22444b02a343c8891a15cd4d7a'},
  {'name':'E217','score':96.5084,'status':'user reported','zip':r'D:\AI+钢铁2\research\20261002_until22\user_requested_more_candidates\packages\E217_CorrectedPooledControl\求放过_bf_tap_predict_round2.zip','sha256':'6a068fc87c4e39208af7db4a410eecc079e6c5cfa3cbf53113d709ba7feedc17'},
  {'name':'IC01_noSAM','score':96.4992,'status':'conversation userreceipt supersedes still-null Steel2 FINAL_REVIEW; no platformverification','zip':r'D:\AI+钢铁2\research\20261003_causal_reset\releases\information_candidate\package\求放过_bf_tap_predict_round2.zip','sha256':'b8d97db6e1da47554316da10b18873ad8ed2b1f9a9080612f605ff3058993679'},
 ],
 'combination_and_minimal_experiments':proposals,
 'limits':E['limitations']+['No score prediction to96.52/96.536; no independent noise floor; no claim all2619jobs are algorithms.','41 causal_reset review files read; their independent implementation/inference receipts not all replayed in this read-only audit.','No access to Steel1 or other process in this subtask; crossproject homology decision deferred to Root.','Historical official scores guide broad direction only; never per-row hidden target reconstruction or training.']}
(OUT/'REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')

md='''# 钢铁2历史机制与来源审查

**主要结论：目前没有证据证明强父模型已经达到不可突破的极限；有证据证明研究中同时存在起点丢失、父模型分布不匹配、小信号不稳定、训练与泛化分离，以及从反馈到下一轮工作的系统延迟。E235 / W07 的完整训练链已经找到，不能继续将“父源缺失”作为无法整合的理由。**

本次只读 D:\\AI+钢铁2，写入本报告目录。没有运行或导入其训练代码，没有加载模型，没有重新训练/推理，也没有触碰任何进程或监督。读取了41个 causal_reset 完成复核，2059个源码/哈希/角色/索引覆盖检查全部通过。这些是审查检查数，不是2059次独立实验，更不是新的得分证据。精确逐项索引在 READONLY_EVIDENCE.json；完整机器可读报告为 REPORT.json。

## 1. 先纠正最关键的整合缺口

E235 完整训练源在 `research/20261002_until22/snapshots/19c608ff0c59b37bfb9b/`，其 warm_sharpness.py SHA256 为 `9a04c1994d89260079e1fd770929c782894a870aff590a44c338211cb6b793ce`。warm_sharpness.py、sharpness.py、experiment_worker.py 的冻结联合标识为 `19c608ff0c59b37bfb9b52ec1b489c88b17060cd368c20f1235fb8bdcc6df54d`。3个实际job、完整曲线、模型、原input及protocol均在该阶段目录；完整导出入口是 export_requested_e235.py / run_requested_e235.py / deployment_scope.py。

父模型不是只有一张提交CSV。`research/20261001_until20/baseline_protocol.py` 包含 cold canonical父、13pool expert、raw_w07_predict、calibrated_w07_predict、nested_bundle 和 get_parent_bundle。`parent_engine/w07/W07_RECIPE.json` 保存19个唯一member图及每个pool recipe/seed；同目录source/distribution.py可构造专家。`parent_engine/canonical/` 下有 canonical_parent.py、legacy_parent_protocol.py 和完整canonical_source/runtime及12个manifest源文件。`20261002_structural_reset/prepare_inputs.py` 和 `20261002_until22/prepare_session.py` 将这些同FIT模型的hash绑定到warm实验。

审查核对3个developmentfold ×8个parentstage，stage内部3fold calibration；13专家的 FIT 范围与对应阶段一致，canonical metadata声明的FIT/query数量一致，3fold FIT分区覆盖且角色排除成立；另核对3fold ×selection/refit ×13=78个warm expert源/权重/metadata。**这说明有重建所需链，不等于本次已冷重训验证或已可直接迁移GPU。**

旧 E235 worker 会把全2754行标签加载进进程，源码显示优化器使用FIT切片且outer在selection之后评估；本次未发现query梯度使用，但这不满足当前严格“query truth物理缺席worker”要求。迁移时必须提取只含FIT标签的capsule，把inner/outer打分留在独立scorer。不要原样上传旧worker。

## 2. 强父究竟由什么组成

W07 raw Time = `.35*actual_baseline + .15*mean(base7) + .5*mean(top16)`。代码变量base6实际上含7项；19个唯一member包括6个T2原expert和13个pool。校准量是自身FIT 3fold OOF上的 `mean(raw_W07 - T2)`，输出减去该均值。它是相对父版本的均值校准，不是用query标签拟合的MAE截距。

Canonical链包含有实际作用的低阶几何：pressure upper−lower、upper/lower除以abs(total)+1e−6、fuel/quality、coke/quality、coal/coke、fuel/coke、air/oxygen、hotair−throat；IMQ13个FIT quantile center，`1/sqrt(1+.5*(z-c)^2)`，fuel_rate×all_quality tensor和ridge .3联合log目标；Time PSpline17knots，主项二阶roughness10、交互项1，包含coal×quality、lowerpress×coke、upperpress×coke。cross-target模型学习logIron−.35logTime或−.5logTime，再用预测Time重建Iron。

原完整输出不能简化为一个MDV2网络：MDV2Time=.75V20Y+.25residual；`original_product=round10(.5MDV2Time+.25upstream_first+.25member1)`；`actual_baseline=2original_product-.5(member0+member1)`；T2Time=.5actual_baseline+.5mean6，Iron=V20YIron。替换actual_baseline、漏round10或混淆upstream_first/restoredexpert，都会比较另一个模型。

13pool专家只直接使用10字段：total_press_diff、upper_press_diff、lower_press_diff、furnace_throat_temp、hot_air_temp、coal_rate、all_quality、air_press_ratio、spout_no、coke_rate。自身FIT标准化后，独立field GELU与product+linear-pair坐标，经field-specific矩阵层、additivehead，`exp(clamp(logmedian_yFIT+head,-25,25))`解码。原median loss为physicalMAE/FITmean，auxiliary_quantiles recipe另加.2归一化pinball(.1,.9)。各recipe/seed是历史固定来源，不能忽略其原配置。

## 3. E235并非整条更新只有5%

`Time_new=W07_Time+Σ c_j(vθ_j−v0_j)+FITmeanTime*Coupling(vθ/FITmeanTime)`，Iron原样保持。12个普通pool系数.03125，pool_base_260975系数.05267857142857143，总和.4276785714285714。13→32 GELU→1的coupling最后层零初始化，但其输出**不再乘这些pool系数**。因此单expert变化确有稀释，不能说E235的全部更新只有5%或必然被42.77%上限限制。

E235同时训练13个共享body/median头，auxiliaryquantile尾头冻结，保留原FIT归一化和targetlogcenter。完整pooled输出physicalTime MAE/FITmean，SAMradius.05，AdamW lr.0003、wd0，batch128，clip5。SAM恢复参数后用第二次梯度，原CPU RNG被恢复；GPU移植要增加CUDA RNG及真实optimizer状态合同。

## 4. 实测结果与可靠性

| 机制 | 三折相对同fold同recipe W07分数变化 | 结论 |
|---|---|---|
| E235 SAM pooled | +.0018031362 / +.0003640411 / +.0044604928，平均+.0022092234 | 初测小幅正，不能代替稳定性 |
| E254 相同机制变更训练随机序列 | −.0113625022 / +.0020719467 / −.0167696765 | 两折退步，初测收益不稳 |
| E217 ordinary pooled | +.0016452264 / 0 / +.0039394347，平均+.0018615537 | 小信号，第二折继承0 |
| E215 member监督 | +.0026455990 / −.0024020760 / +.0027041800 | 混合，不是全折优胜 |

E235原selection epochs=1/16/11，fullFIT采用预先固定median11，2754行全量head重训。官方用户回执E23596.5136、E21796.5084、同11轮去SAM的IC01为96.4992；平台未在本次独立查询。IC01的本地FINAL_REVIEW仍为official=null，报告不将这个过时字段当成没有结果。IC01是有价值的同clock对照，但梯度计算量由两遍变一遍；这一次官方差异支持保留SAM强对照，不证明所有结构都应使用SAM。E235完整包SHA256 `010e0e6acd4cf612dd646fa9c77d6196f9af3f22444b02a343c8891a15cd4d7a`。

初测、重排、官方结果共同说明：没有可据此宣称96.52的候选；tiny improvement不稳定。seed改变也会改变coupling初始化，因此不唯一归因为训练顺序。该证据排除的是该已测配方的稳定突破主张，并不排除SAM或13expert全部家族。

## 5. 为什么一直难以转成突破

**父世界变化有实测支撑。** dev0 selectionFIT1100使用733/734 OOF teacher，inner276使用1100 teacher；outerFIT1376使用917/918 teacher，outerquery689使用1376 teacher。事后同row切换parent后A/B平均绝对变化分别1.1493/.9112分钟、残差符号改变82/1100与16/276。A/B signed残差gap .52795，spout组成仅解释.04876，within部分.47919；共同TR-OOF后gap仍.50848。不能用一个全局偏移解决，也不能仅归因样本量；成员、预处理及校准同时变。事后B的TR-OOF涉及其他B标签，不能拿回当selection teacher。

**冷替换经常先丢失强父已有的结构。** cold cross-target exchange虽略胜privatecontrol，innerTime约7.013分钟仍远逊W07约4.990；cubic learnededge从8.174改善到6.024，FIT4.278，仍有泛化gap；privilegedteacher约9.66分钟本身弱，无法成为强蒸馏目标。Hodge cycle从25.87分钟压到1e−6，inner仅6.23687→6.23201，仍远逊父。数学性质被优化不等于最终风险降低。

**warm和memory另有监督/梯度问题。** 很多真实active机制FIT改善、inner恶化或选0；crossmoment gate真实变化但active−masked差异约0.0000584分钟，实际路径几乎没有影响；Fishr方差风险下降但最好点0。这与冷替换欠拟合是不同问题，不能统一解释为“CPU/GPU不够”或“该类网络已经失败”。

**吞吐损失不只在训练。** 近期8pair审计中7pair有FIT计时，合计211.43秒、median5.21秒、5/7低于7秒，但source-ready→launch例子约248–283秒、lastcold→rootreview约120–684秒，每pair8次freshprocess冷导入各约20–34秒。计时仅局部样本，不是全天平均；足以说明单纯堆GPU线程无法解决准备/串行闭环/复核排队延迟。应使用已验证的常驻执行器处理冻结job，改变代码时只跑必要gate，完整finalizer仍保留独立进程；研究决定和候选交付应有分离的队列与提前冻结时限。

## 6. 最值得保留的组件与不能夸大的证据

1. **完整W07/T2低阶几何、真实同FIT 13expert初始化、原output解码链**：必须保留作强对照，也可为新结构提供合法FIT teacher/初始化。不要降格成仅testCSV。
2. **E235 pooled physicalL1和SAM强对照**：已提交、可重建，值得作为比较起点；不是“已证明最优”或新收益保证。
3. **label-aware memory + training-only physicalTime companion**：共享aux梯度对相同detachedcontrol有实效；dev0shared4.94607胜parent4.98994，但dev1冻结26shared4.72140仍逊parent4.71132。因此是可继续研究的表示组件，不是合格新包。
4. **真实反馈驱动的机制提案/执行基础设施**：当前source、freeze、review和历史replay存在，不能说毫无自主闭环；仍不可把有限prefix replay称完整Dream-RSI、盲OODpolicy评估或预测NN自己写科研代码。

Physicalcompanion图SHA256 `7bf7ae2f2ef5db12611cf0f8a4f83891923f3c6c55fe06be18696db873de904a`，adapter SHA256 `28deed47d36d0022e874a624e7ee317f2fa852705ee02ee06895bd0c81e58b68`。归一化label=(Time−FITmedian)/FITstd，main输出parent+FITstd*primary，aux输出FITmedian+FITstd*aux；两项都physicalL1/FITmean，权重1+1，aux不部署。detached/shared只改变aux到共享latent的梯度。selfmemory对角排除，但FITlabel globalmean/std并不逐行独立。MetaBalance曾试过，dev1比原shared更差，不能再将“平衡aux梯度”换名当未探索。

## 7. 下一轮应怎么组合

优先把已经找到的完整强父链移到合法FITcapsule和GPU中，先通过同函数输出及真实状态恢复，再开始新机制。现在缺的是**强起点可比较、训练/服务任务一致、最终物理目标直接监督、跨fold复核**同时成立的结构，不是缺一个新名词。

提出给独立研究模型的最小测试，而非立即启动或承诺收益：

- 检查同一个合法teacher在correction训练和serving保持一致，配对现有OOF→fullFIT世界切换及parent-only。必须先查旧V36/disjointteacher和Steel2原历史，重名重复的部分不重开。
- 在完整强父低阶几何和最终physicalTime监督上，检验全21连续输入加类别的共享表示是否提供实质互补；配对detached/sharedphysicalcompanion，而不是同时加入十个模块。此前fieldbridge等负结果必须列入同构审查。保持SAM强对照，避免把仅10字段13expertwarm等同全输入新结构。
- DeepSeek和本线结合前，先在合法同FIT同fold同单位的训练OOF residual上测互补，选少数不同机制families做crossfit combiner。141个cache逐位复现不代表141个独立信号，本审查不验收DeepSeek；历史test预测不能成为监督，不能按官方反馈调组合权重。

所有新机制仍只own-inner选择完成checkpoint后冻结，outer仅最终blind检验；未看分支不造收益。noise floor未校准，parent不是已证极限，fullrawcontext/teacher一致性的组合也尚未证明能赢。GPU可以缩短计算，但应先修正证据链与任务定义，再让独立提案模型以真实反馈调度。

## 8. 路径与重建入口

以下路径均为只读源；完整SHA256在REPORT.json source_index中，全部已按文件实际内容复核。

'''
for r in refs:
    md+=f"- `{r['path']}` — SHA256 `{r['sha256']}`\n"
md+='\n附：41个当前已读rootreview的完整路径与哈希见REPORT.json causal_reset_review_index；逐项索引和角色核对见READONLY_EVIDENCE.json。当前无新训练、无新候选、无新官方成绩。\n'
(OUT/'REPORT.md').write_text(md,encoding='utf-8')
print(json.dumps({'report_json':str(OUT/'REPORT.json'),'report_md':str(OUT/'REPORT.md'),'missing_source_refs':[r['path'] for r in refs if not r.get('exists',True)],'bytes':[(p.name,p.stat().st_size) for p in [OUT/'REPORT.json',OUT/'REPORT.md']]},ensure_ascii=False))
