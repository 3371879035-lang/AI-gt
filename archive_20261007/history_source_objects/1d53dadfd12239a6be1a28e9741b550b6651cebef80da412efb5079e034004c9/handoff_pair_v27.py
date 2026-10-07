"""Bind tested source, freeze the new limited phase and hand off to the local driver."""
import subprocess
from datetime import datetime
from common import ROOT, PYTHON, read, write, sha
phase=ROOT/'pair_origin_v27'
if not read(phase/'TESTS.json')['passed'] or not read(phase/'ACTUAL_PRE_FREEZE_GATE.json')['passed']:
    raise ValueError('Necessary actual tests incomplete')
if (phase/'SESSION.json').exists():
    raise FileExistsError('Already frozen; no duplicate handoff')
if read(phase/'ACTUAL_PRE_FREEZE_GATE.json')['source_sha256']!=sha(phase/'pair_model.py'):
    raise ValueError('Checked source changed')
result=subprocess.run([str(PYTHON),'-X','utf8','-B',str(phase/'controller.py'),'prepare'],cwd=phase,check=True,capture_output=True)
print(result.stdout.decode('utf8'),flush=True)
print(subprocess.run([str(PYTHON),'-X','utf8','-B',str(phase/'launch.py')],cwd=phase,check=True,capture_output=True).stdout.decode('utf8'),flush=True)
p=read(ROOT/'PAIR_INTERPOLATION_ORIGIN_PROPOSAL.json')
p.update(status='independently_frozen_finite_training_started',independently_frozen=True,training_started=True,
         engineering_tests=read(phase/'TESTS.json'),actual_FIT_gate=str(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
         actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
         frozen_session_sha256=sha(phase/'SESSION.json'),new_source_sha256=sha(phase/'pair_model.py'))
write(ROOT/'PAIR_INTERPOLATION_ORIGIN_PROPOSAL.json',p)
c=dict(phase=phase.name,controller=str(phase/'controller.py'),status='frozen_finite_training_started',
       updated=datetime.now().astimezone().isoformat(),previous_actual_jobs_completed_and_reviewed=1203,
       counts_include_controls_and_blind_refits=True,prior_independent_audit_complete=True,
       engineering_tests=read(phase/'TESTS.json'),frozen_session_sha256=sha(phase/'SESSION.json'),
       previous_review=str(ROOT/'channel_origin_v26/FEEDBACK_REVIEW.json'),
       model_source_sha256=sha(phase/'pair_model.py'),scientific_promotion=False,new_submission_created=False)
if (phase/'DRIVER.json').exists():c['driver']=read(phase/'DRIVER.json')['identity']
write(ROOT/'CURRENT_PHASE.json',c)
prefix='''最新阶段覆盖：pair_origin_v27已43工程tests(17new+14warm+12sequential)及三actualFIT端点控制通过，独立freeze启动；DRIVER身份以该文件/当前snapshot为准，不重复。27inner设计：9组合三个fold，初轮21含实际强控/普通risk/warm mixupcontinue，后两反馈波ownfold Bayesian按实际inner选择未见warmexpand或raw22 direct。运行snapshot不改。各fold只audited ownFIT capsule，原warm/sequential source逐字节实际V12/V25。

新风险same-spout_no FIT minibatch pairs/alpha1固定；raw22混合后expert各自重算product，7冻结reference不变。warm损失监督(r_i=y_i-b_i)的凸混合与expert-change delta，b_i in-sample ownFIT明确非OOF；不称fullT2在虚拟x处输出。真实query完整restored七网络/round10Product公式、旧Ironexact。Direct原uniformGLU dual，仅raw22，忽略parentNaN；FIT统计/targetunit只原FIT真实rows。Ordinary旧完整轨迹必须exact；lambda1/identity输入/目标/梯度/参数更新exact，有限16warmepochs/120coldexposure同初始化同optimizerupdates。独立pairRNG不改变旧batchorder。唯一初始test探针unused legacy gradNone已正确处理，生产代码未为该probe改变，记录PAIR_PRE_FREEZE_REPAIR；0官方训练失败。

先全部blindhash和九实际普通risk fullcurves/三个V25events、六森林/actualT2精确通过PRE_METRIC_GATE，再metrictruth。完成后root亲读新增RESULT/代表CURVES/真实pairRMS与gradient/父子/replay，独立audit_pair_v27.py重建所有warm/new/oldcold完整FIT轨迹、参数与保存推理；未完成全audit不能称全review。更新reviewed_jobs和cause proposal，未有新score或candidateZIP。V26及其audit正常完成绝不重启；此前1203actualuniquejob已review含controls/refits不是1203算法。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=old.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract')
prompt=prefix+old[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',a)
pub=(ROOT/'publish.py').read_text(encoding='utf8')
pub=pub.replace("'PAIR_INTERPOLATION_HOMOLOGY.json'}","'PAIR_INTERPOLATION_HOMOLOGY.json','PAIR_PRE_FREEZE_REPAIR.json'}")
pub=pub.replace("'channel_normalization_v26'):","'channel_normalization_v26','pair_interpolation_v27'):")
pub=pub.replace("'channel_origin_v26'):","'channel_origin_v26','pair_origin_v27'):")
pub=pub.replace("'channel_normalization_v26') and not", "'channel_normalization_v26','pair_interpolation_v27') and not")
(ROOT/'publish.py').write_text(pub,encoding='utf8')
print(dict(status='new_frozen_phase_started',phase=str(phase),tests=43,session_sha256=sha(phase/'SESSION.json')))
