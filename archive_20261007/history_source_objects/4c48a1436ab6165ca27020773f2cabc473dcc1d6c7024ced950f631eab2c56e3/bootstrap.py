"""Initialize this authorized night without reopening the expired session."""
from __future__ import annotations
import hashlib,json,shutil
from pathlib import Path
import baseline_protocol as base
from runner import ROOT,save,now

def initialize():
    if (ROOT/'SETTINGS.json').exists():raise RuntimeError('Session already initialized; do not reset history')
    for d in ('data','jobs','results','status','artifacts','logs','proposals','snapshots'):(ROOT/d).mkdir(parents=True,exist_ok=True)
    for name in ('dataset.npz','protocol.json'):shutil.copyfile(base.DATA/name,ROOT/'data'/name)
    references=[]
    for fold in ('dev0','dev1','dev2'):
        b=base.get_parent_bundle(fold,kind='t2');dest=ROOT/'data/parents'/fold;dest.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(b['prediction_path'],dest/'predictions.npz');shutil.copyfile(b['metadata_path'],dest/'metadata.json')
        references.append({'fold':fold,'verified_original':b['prediction_path'],'prediction_sha256':base.sha(dest/'predictions.npz'),
            'metadata_sha256':base.sha(dest/'metadata.json'),'recipe_sha256':b['metadata']['parent_recipe_hash']})
    settings={'schema':'bounded_structural_research_20261001_v1','start_at':now().isoformat(),
        'freeze_at':'2026-10-01T01:00:00+00:00','no_new_training_after':'2026-10-01T01:30:00+00:00','stop_at':'2026-10-01T02:00:00+00:00',
        'timezone':'Asia/Shanghai','python':r'D:\python\python.exe','dynamic_cpu_memory_parallelism':True,
        'official_best_archived_only':96.513,'local_comparison':'same data/protocol and exact fold-local T2; W07b rebuilding separately',
        'no_paid_api':True,'no_cloud_gpu':True,'no_rl':True,'no_automatic_competition_submission':True,
        'query_rows_not_in_training_dataset':True,'historical_development_partitions_reused':True}
    save(ROOT/'SETTINGS.json',settings);save(ROOT/'BASELINE_IDENTITY.json',{'references':references,'source_contract':base.source_contract('t2')})
    save(ROOT/'SUPERVISOR_STATE.json',{'reviewed_jobs':[],'proposals_reviewed':[],'notes':'New authorization ends October 1 10:00 Beijing; old Sep30 session remains closed.'})
    x,y,ids,names,p=base.load_dataset();groups=[[0,1,2,3,4,12,14],[5,6,7,18,19,20],[8,9,10,11,13,15],[16,17,21]]
    common={'family':'joint_pc','dim':12,'max_epochs':180,'eval_every':5,'patience':35,'min_epochs':20,'batch_size':128,'lr':.002,
        'feature_groups':groups,'task_weights':[1,1],'origin':'independent','target_steps':3}
    specs=[
        ('C001_AttentionJointPC',{**common,'attention':True},['attention','predictive_coding','independent_origin'],
         'Joint target-conditioned energy may learn task-relevant inference, unlike input-only or artificial-noise PC.'),
        ('C002_IndependentJointPC',{**common,'attention':False},['predictive_coding','independent_origin'],
         'The same target/latent energy without Attention tests whether cross-group mixing helps.'),
        ('C003_IndependentK0Control',{**common,'attention':False,'target_steps':0},['control','independent_origin'],
         'Same feedforward skeleton without energy updates controls for ordinary supervised feature learning.'),
        ('C004_AttentionParentTime',{**common,'attention':True,'origin':'parent','task_weights':[0,1]},['attention','predictive_coding','existing_direction'],
         'Honest parent-relative target inference may exploit residual structure while retaining the original Iron prediction.'),
        ('C005_ConditionalDensityParent',{'family':'conditional_density','origin':'parent','parent_context':True,'task_weights':[0,1],
          'components':3,'width':32,'max_epochs':200,'patience':35,'eval_every':5,'batch_size':128,'lr':.002},['density','existing_direction'],
         'Learn a continuous conditional residual distribution and deploy its median, instead of a noise predictor or ordinal residual.'),
        ('C006_ConditionalDensityIndependent',{'family':'conditional_density','origin':'independent','task_weights':[1,1],
          'components':3,'width':32,'max_epochs':200,'patience':35,'eval_every':5,'batch_size':128,'lr':.002},['density','independent_origin'],
         'An independent continuous density may learn a different conditional target structure than parent ensembles.')]
    experiments=[]
    for index,(eid,cfg,tags,hypothesis) in enumerate(specs):
        experiments.append({'experiment_id':eid,'mechanism_id':eid,'parent_id':'canonical_fixed_T2_seven_network_v1',
            'mechanism_parent_experiment':None,'family':cfg['family'],'config':cfg,'seeds':[261001],'folds':['dev0','dev1','dev2'],
            'hypothesis':hypothesis,'structural_edit':'joint inferred target state and latent state' if cfg['family']=='joint_pc' else 'continuous conditional target CDF',
            'component_edits':['energy/target_state','training/objective'] if cfg['family']=='joint_pc' else ['target/conditional_distribution','decision/median'],
            'tags':tags,'priority':index,'experiment_order':index,'estimated_cost_seconds':1200.,'observed_history_ids':[],
            'external_evidence_refs':['overnight_20260930 B015 Gaussian-denoiser failure','B017 input-latent PC inert/weak','matched receipts 20261001 W07b gain, deep network decline'],
            'claims_scope':'LOCAL ONLY; reused historical dev partitions; not an untouched confirmation or official score'})
    save(ROOT/'proposals/C001_initial_mechanisms.json',{'batch':'C001','created_at':now().isoformat(),'experiments':experiments,
        'not_a_seed_parameter_sweep':True,'confirmation_plan':'Additional seeds and W07b exact recipe comparison only after learning mechanism diagnostics; frozen finalists reuse historical confirmation honestly.'})
    text='''用户授权本次高炉研究至2026年10月1日北京时间10:00。此目录独立于已关闭的09/30会话，使用 D:\\python\\python.exe。
每半小时先 runner.py snapshot 做短检查，读取新增完成或失败的 results、代表性 curves、同checkpoint K0/K1/K3 和父子差异。正在训练无新结果不能当失败；无新证据且资源已满就结束检查，不等待。
有有效负结果时诊断目标、学习机制、泛化差距和实现问题，提出实际不同的结构/监督方式/建模起点，写带因果证据的proposal，测试后冻结再排队；已清楚失败不要求再补两三个种子。用户要求保留Attention+联合预测编码、独立联合预测编码，以及T2/W07结构机会，但同一失败配方须转向。
必须由Codex模型读取反馈设计下一批。exploration.py update 用只见历史前缀的policy mutation/replay调整分支预算/顺序/停滞机制；daemon只执行被冻结的实验，不调用收费模型API、不把参数轮换称模型自我研究。未知支线无收益，已使用dev折/seed不可冒称独立世界或未触碰留出。
比较同recipe的本地父版本，官方最高96.513仅归档，不进fit、early-stop、policy reward或输出校准。七网络T2为首批合法折内父；W07b必须当前训练子集内重新构建19成员和OOF校准，禁止旧全数据OOF校准平移或部署权重用于留出评价。
只用官方训练数据；query标签、未来信息、测试集反推标签、外部数据/权重、虚构样本时间/序列、手工逐行结果修正禁用。所有源码/目标变换/预测来源和epoch选择均留证；保存加载一致只证明可复现，不自动证明数据或算法合规。此前的数据官方版本凭证待完善要如实报告。
按实时CPU/RAM动态多个进程，每worker线程1；核对进程PID+创建时间+exe+cmdline再恢复，不重复启动。model代码可增加新文件而不修改在训snapshot。D:\\AI+钢铁1允许只读相关证据，不修改。保护root其它脏修改，源码和精简聚合证据按已授权保存到GitHub，不发布原始数据/行级标签。
09:00优先冻结候选并额外种子/W07本地匹配确认；09:30不新开训练；10:00结束所有本会话训练，保存完整记录/报告和适当离线候选，推送本任务源码与精简证据到 codex/overnight-20261001，随后暂停 dream-rsi-2。不得延长到下一夜，不自动上传比赛、租GPU、使用RL或收费API。没有有价值变化保持安静，仅在结果、故障、需用户操作、收尾时通知。
'''
    (ROOT/'SUPERVISOR.txt').write_text(text,'utf-8')
    print(json.dumps({'initialized':True,'dataset_shape':list(x.shape),'parent_recipe_hash':base.recipe_hash(),'proposal':str(ROOT/'proposals/C001_initial_mechanisms.json')},ensure_ascii=False))
if __name__=='__main__':initialize()
