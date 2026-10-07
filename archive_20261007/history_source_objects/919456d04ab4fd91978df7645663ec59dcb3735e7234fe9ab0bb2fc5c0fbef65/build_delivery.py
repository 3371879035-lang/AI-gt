"""Package actual fitted full models separately from result-only submissions."""
import shutil
from pathlib import Path
from evidence import ROOT,read,write,sha
PYFILES=['evidence.py','prepare.py','test_preflight.py','sensitivity.py','teacher_worker.py','runner.py','assemble_training.py','head_worker.py','infer.py','build_delivery.py','verify_delivery.py','retrain.py','bounded_geometry.py','test_training.py']
def build():
    s=read(ROOT/'SESSION.json');r=read(ROOT/'FROZEN_RECIPES.json')
    if sha(ROOT/'FROZEN_RECIPES.json')!=s['frozen_recipes_sha256']:raise ValueError('Recipe freeze mismatch')
    package=ROOT/'delivery/TOP5_FULL_MODEL_ENGINEERING';package.mkdir(parents=True,exist_ok=True)
    if (package/'MODEL_MANIFEST.json').exists():raise FileExistsError('Do not replace a sealed full delivery')
    for n in PYFILES:shutil.copy2(ROOT/n,package/n)
    shutil.copytree(ROOT/'source',package/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
    shutil.copy2(ROOT/'FROZEN_RECIPES.json',package/'FROZEN_RECIPES.json')
    full=read(ROOT/'teachers/full_test/RESULT.json');modeldir=Path(full['models'])
    if full['fit_rows']!=2754 or full['query_targets_present']:raise ValueError('Full-data T2 fit required')
    shutil.copytree(modeldir,package/'models/t2',dirs_exist_ok=True)
    provenance=[]
    for c in r['candidates']:
        target=package/'models'/c['id'];target.mkdir(parents=True,exist_ok=True)
        for h in c['heads']:
            f=ROOT/'heads'/c['id']/h['origin_fold'];m=read(f/'RESULT.json')
            if m['full_train_rows']!=2754 or m['external_query_or_test_inputs_present'] or sha(f/'model.pkl')!=m['model_sha256']:raise ValueError('Full refit not verified')
            shutil.copy2(f/'model.pkl',target/(h['origin_fold']+'.pkl'));provenance.append(m)
    write(package/'TRAINING_PROVENANCE.json',dict(full_training_rows=2754,official_source_hashes=s['official_source_hashes'],teacher_fit_count=len(s['teacher_jobs']),
        full_refit_head_count=len(provenance),heads=provenance,original_689_not_used_as_policy_reward=True,full_refit_uses_all_official_training_rows=True,
        independent_confirmation_claim=False,official_score=None,guaranteed_improvement=False))
    (package/'requirements.txt').write_text('numpy\npandas\nscipy\nscikit-learn\ntorch\njoblib\nthreadpoolctl\npsutil\n',encoding='utf-8')
    (package/'README.txt').write_text('五条路线的全量训练与322样本实验导出\n\n状态：真实全量重训模型，尚无这五个新包的官方成绩。不能把历史折内分数赋给本包。\n每条路线将原先三个内层冻结配方各自在2754条官方训练行上重训，等权组合。步骤和mix固定，不用outer或测试成绩再次选择。部分原配方mix=0会退回T2。\nIron使用同一从官方全量数据冷训练的T2主干，仅Time有所不同。全部权重只在官方数据上训练，未下载外部预训练权重；并不是TabPFN-2.5权重。\n\n推理（不需要训练标签或缓存预测）：\nD:\\python\\python.exe -X utf8 -B infer.py --samples 官方数据/test_samples.csv --features 官方数据/test_features.csv --out 输出目录\n可用--candidate 单独选择目录名。结果每个目录内只有result.csv被压入求放过_bf_tap_predict_round2.zip。\n\n全流程从官方CSV冷重训（另建空工作目录，绝不覆盖本包）：\nD:\\python\\python.exe -X utf8 -B retrain.py --data 官方CSV目录 --workdir 新的空工作目录\n包括20个独立排除查询的T2教师、嵌套memory教师、Jacobian、15个最终模型以及fresh-process导出检查。训练随机性和数值环境可能造成小数差异；推理同环境的冻结模型会复验。\n\n数据边界：所有episode查询均排除于自己的support教师和全部memory教师，行级OOF教师排除预测行；adapter只接收FIT数组。原689确认行进入最终2754重训，不进入探索奖励，也不再次报告独立验证分。\n折内开发划分曾重复使用，五路线是研究短名单；此全量等权扩展没有独立验证成绩，不保证提升。\n\n本工程包含FIT记忆和本地模型，仅用于赛事；不可公开发布。源码/聚合证据可另行留档，数据/模型不上传公开GitHub。\n',encoding='utf-8')
    manifest={p.relative_to(package).as_posix():sha(p) for p in package.rglob('*') if p.is_file()}
    write(package/'MODEL_MANIFEST.json',dict(files=manifest,actual_full_training=True,cached_test_prediction_files_present=False))
    write(ROOT/'DELIVERY_BUILD.json',dict(package=str(package),model_manifest_sha256=sha(package/'MODEL_MANIFEST.json'),models=15,teachers=20,full_training_rows=2754))
    print('Sealed full model engineering package: '+str(package),flush=True)
if __name__=='__main__':build()
