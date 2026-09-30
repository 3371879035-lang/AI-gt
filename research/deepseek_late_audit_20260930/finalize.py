"""Verify the fresh kit and package the updated five-candidate portfolio."""
from pathlib import Path
import json,hashlib,zipfile,shutil
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1];OUT=REPO/'releases/five_candidates_20260930_late'
def read(p):return json.loads(Path(p).read_text('utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    current=read(OUT/'CANDIDATE_INDEX.json');fresh=read(OUT/'MODEL_REPRODUCTION/packages/CANDIDATE_INDEX.json')
    old=read(REPO/'releases/five_candidates_20260930/CANDIDATE_INDEX.json')
    checks=[]
    query=pd.read_csv(REPO/'research/t2_full_reproduction_20260930/clean_room_final/T2_model_reproduction/data/test_samples.csv',dtype={'sample_id':str})
    for i,(a,b) in enumerate(zip(current['candidates'],fresh['candidates'])):
        assert a['candidate']==b['candidate'] and a['csv_sha256']==b['csv_sha256']
        if i<3:assert a['csv_sha256']==old['candidates'][i]['csv_sha256']
        p=Path(a['zip'])
        with zipfile.ZipFile(p) as z:
            assert z.namelist()==['result.csv'];payload=z.read('result.csv')
        import io
        df=pd.read_csv(io.BytesIO(payload),dtype={'sample_id':str})
        assert df.shape==(322,3) and df.columns.tolist()==['sample_id','pred_tap_iron','pred_tap_time_len']
        assert df.sample_id.is_unique and df.sample_id.tolist()==query.sample_id.tolist()
        assert np.isfinite(df.iloc[:,1:].to_numpy()).all() and (df.iloc[:,1:].to_numpy()>0).all()
        checks.append({'candidate':a['candidate'],'csv_sha256':a['csv_sha256'],'zip_sha256':sha(p),'fresh_process_parameter_inference_csv_exact':True,'schema_and_id_order_correct':True,'new_vs_previous_five':i>=3})
    save(ROOT/'DELIVERY_VERIFICATION.json',{'checks':checks,'all_five_exact':True,'reproduction_is_not_a_validation_score':True})
    save(OUT/'DELIVERY_VERIFICATION.json',read(ROOT/'DELIVERY_VERIFICATION.json'))
    for n in ('SUMMARY.json','ARTIFACT_AUDIT.json'):shutil.copy2(ROOT/n,OUT/n)
    report='晚间新增铁线核对与更新后的五个候选\n\n前三份与上一合集的CSV相同；04/05是新增参数推理版，替换上一合集的Huber和内部验证比例候选。\n01训练期校正W07b；02深网络；03窄深网络；04铁k3.5+T2时长；05铁k3.5+训练期校正W07b时长。\n五份均无新的官方评分承诺。每次只上传子目录中的求放过_bf_tap_predict_round2.zip。\n\n核对发现：overshoot强模型已用全部2754条标签拟合，再在其中三折上评估；不能作为泛化证据。\n本次重新训练每折的全部V18E/V19A谱系，基线铁列与本地T2父版本完全一致。\nk3.0平均分差-0.002099；k3.5为-0.004631；k4.0为-0.007911。时长保持父版本时的分差，非官方分。\n本地略差仍保留k3.5作为风险测试，但没有三折均改善证据。\n\n原始Iron-NN与lineB也用了全训练父模型；补做的NN匹配父对比仍显示该次具体配方明显落后。\n0.542的单位为吨，即542kg；时长的单位为分钟。\nV17模型文件与推理产物已核验；高输出相关性本身不能证明没有互补误差信息。\n原版W07b使用测试批次均值和冻结预测；这里改为真实模型参数与固定训练期校正，哈希/旧分数不可沿用。\n\n完整离线参数套件位于MODEL_REPRODUCTION：python run.py . 官方测试CSV目录 packages\n该套件不读取冻结测试预测作为推理输入。五个CSV已由独立进程逐字节复现。\n官方数据更新出处证明仍待补齐。本次证据不足以给全部历史方案作合规背书。\n'
    (OUT/'README.txt').write_text(report,encoding='utf-8');(ROOT/'FINAL_REPORT.txt').write_text(report,encoding='utf-8')
    kit=OUT/'MODEL_REPRODUCTION'
    (kit/'README.txt').write_text('离线推理：python run.py . 官方测试CSV目录 packages\n固定参数，只读取test_samples.csv和test_features.csv。禁止输入测试标签。\n25个新专家及T2祖先模型参数已包含。前三份沿用先前候选，后两份变更铁列。\n权重来自给定训练数据，官方更新出处凭据仍需保留。\n',encoding='utf-8')
    manifest={p.relative_to(kit).as_posix():sha(p) for p in kit.rglob('*') if p.is_file() and 'packages' not in p.parts and p.name!='PARAMETER_MANIFEST.json'}
    save(kit/'PARAMETER_MANIFEST.json',manifest)
    bundle=OUT/'更新后的五个候选_含铁线_20260930.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for c in current['candidates']:
            p=Path(c['zip']);z.write(p,f'{c["candidate"]}/{p.name}')
        for n in ('README.txt','CANDIDATE_INDEX.json','SUMMARY.json','ARTIFACT_AUDIT.json','DELIVERY_VERIFICATION.json'):z.write(OUT/n,n)
    save(ROOT/'RELEASE_MANIFEST.json',{'bundle':str(bundle),'bundle_sha256':sha(bundle),'candidates':checks,'previous_three_preserved':True,'two_new_parameter_based_iron_candidates':True})
    print(json.dumps({'bundle':str(bundle),'bundle_bytes':bundle.stat().st_size,'all_five_csv_exact':True,'two_new_candidates':checks[3:]},ensure_ascii=False))

if __name__=='__main__':main()
