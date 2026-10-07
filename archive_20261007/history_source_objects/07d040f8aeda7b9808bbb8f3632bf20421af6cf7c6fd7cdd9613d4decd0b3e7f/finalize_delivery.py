"""Bind the five final ZIPs to independently reloaded model inference."""
from pathlib import Path
import json, hashlib, zipfile, importlib.util, sys, socket
import numpy as np

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
RELEASE=REPO/'releases/five_candidates_20260930'
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    index=read(RELEASE/'CANDIDATE_INDEX.json')
    kit=RELEASE/'MODEL_REPRODUCTION'
    independent=read(kit/'CANDIDATE_INDEX.json')
    assert [v['candidate'] for v in index['candidates']]==[v['candidate'] for v in independent['candidates']]
    exact=[]
    for a,b in zip(index['candidates'],independent['candidates']):
        assert a['csv_sha256']==b['csv_sha256']
        with zipfile.ZipFile(a['download_zip']) as z:
            assert z.namelist()==['result.csv']
            assert hashlib.sha256(z.read('result.csv')).hexdigest()==b['csv_sha256']
        exact.append({'candidate':a['candidate'],'result_csv_sha256':b['csv_sha256'],'independent_kit_csv_exact':True,'zip_sha256':sha(a['download_zip'])})
    # Row and batch checks are about inference boundaries, not generalisation scores.
    sys.path.insert(0,str(ROOT))
    import infer_candidates as inf
    spec=importlib.util.spec_from_file_location('batch_check_t2',REPO/'research/overnight_20260930/canonical_source/runtime.py')
    rt=importlib.util.module_from_spec(spec);spec.loader.exec_module(rt)
    # Initialise SSL-dependent libraries before disabling inference networking.
    import ssl
    import sklearn
    socket.socket=lambda *a,**kw: (_ for _ in ()).throw(RuntimeError('Network disabled'))
    data=REPO/'research/t2_full_reproduction_20260930/clean_room_final/T2_model_reproduction/data'
    frame=rt.read_frame(data,'test');model_root=REPO/'research/t2_full_reproduction_20260930/clean_room_final/T2_model_reproduction/models'
    parent,parts=rt.predict_frame(frame,models=model_root,return_parts=True)
    frozen=read(ROOT/'FROZEN_SELECTION.json')
    def all_predict(query):
        p,s=rt.predict_frame(query,models=model_root,return_parts=True);out=[]
        for c in frozen['candidates']:
            if c['kind']=='world':t=np.mean([inf.predict_member(ROOT/'models'/f'{j}.pt',query) for j in c['jobs']],axis=0)
            else:
                m=np.array([inf.predict_member(ROOT/'models'/f'{q["rebuilt_job"]}.pt',query) if 'rebuilt_job' in q else s['expert_times'][rt.SEEDS.index(q['seed'])] for q in c['members']])
                t=.5*(.7*s['actual_baseline_time']+.3*m[c['roles']['base6']].mean(0))+.5*m[c['roles']['top16']].mean(0)-c['training_only_calibration_minutes']
            out.append(np.c_[p[:,0],t])
        return out
    full_predictions=all_predict(frame)
    one_predictions=all_predict(frame.iloc[[0]].copy())
    order=np.random.default_rng(918).permutation(len(frame))
    shuffled_predictions=all_predict(frame.iloc[order].copy())
    batch_checks=[]
    for c,a,b,d in zip(frozen['candidates'],full_predictions,one_predictions,shuffled_predictions):
        ds=float(np.max(abs(a[order]-d)));do=float(np.max(abs(a[0]-b[0])))
        assert ds<0.0001 and do<0.0001, (c['id'],ds,do)
        batch_checks.append({'candidate':c['id'],'shuffle_max_difference':ds,'alone_row_max_difference':do,'tolerance':0.0001,'units':['tons','minutes']})
    verification=read(ROOT/'DELIVERY_VERIFICATION.json')
    verification.update(independent_kit_test_pending=False,independent_kit_five_csv_exact=exact,row_batch_checks=batch_checks,
        tested_inference_scope='Frozen parameters to feature-only input. This is not a new independent validation score or organiser compliance determination.')
    save(ROOT/'DELIVERY_VERIFICATION.json',verification);save(RELEASE/'DELIVERY_VERIFICATION.json',verification)
    selection={'criterion':frozen['criterion'],'order_frozen_before_refits':True,'actual_t2_reference_is_local_parent':True,'refits_completed':len(frozen['jobs']),
        'candidates':index['candidates'],'known_limits':['New model refits differ from old cached predictions; no fresh independent local scores are claimed.','No new official evaluations have been received.','Official dataset update origin documentation remains incomplete.'],
        'former_gate_result_is_not_a_rejection_requirement':True,'archive_world_metrics_are_not_new_model_scores':True}
    save(ROOT/'FINAL_SELECTION.json',selection);save(RELEASE/'FINAL_SELECTION.json',selection)
    old_sha=read(ROOT/'AUDIT.json')['official_receipts_verified_from_local_record_only']['reference_csv_sha256']
    assert old_sha not in {v['csv_sha256'] for v in index['candidates']}
    assert len({v['csv_sha256'] for v in index['candidates']})==5
    instructions='五个候选结果包，2026-09-30\n\n这是下载合集，不是比赛提交包。解压后，每次上传一个子目录中的“求放过_bf_tap_predict_round2.zip”。\n五份均为322条预测，内层ZIP只有result.csv。单位：出铁量为吨，出铁时长为分钟。\n\n推荐测试顺序：\n01 T2W07b_TrainCal_Rebuilt：19成员组合，取消测试批次均值校正，用训练期折外校正量。\n02 deep_c238_Rebuilt：四层时长网络、四种子平均，完全采用该路线的时长输出。\n03 narrow_c41_Rebuilt：宽度10、三层时长网络、四种子平均。\n04 huber_c16_Rebuilt：Huber训练目标、两种子平均。\n05 wf10_c66_Rebuilt：内部选轮验证比例30%、两种子平均。\n\n五个不同风险候选，不要求本地超过T2才允许测试。没有官方新分数保证。\n这些是重新训练并保存真实参数的版本，不是原始DeepSeek包的字节副本。\n每个result.csv均已由独立模型推理套件逐字节复现，未使用测试标签、批次均值校正或联网预测。\n原始研究的443条账本对应367个不同世界名；最后确认复用既有预测，不能作为新留出验证。\n本次不能对全部历史方案作合规背书；官方数据更新出处证明仍需补齐。\n\n审计和参数复现说明在同目录中。MODEL_REPRODUCTION保存在本地发布目录，不在此下载合集里，不能当作结果包上传。\n'
    (RELEASE/'README.txt').write_text(instructions,encoding='utf-8')
    bundle=RELEASE/'五个候选结果包_20260930.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for v in index['candidates']:
            p=Path(v['download_zip']);z.write(p,f'{v["candidate"]}/{p.name}')
        for name in ('README.txt','CANDIDATE_INDEX.json','FINAL_SELECTION.json','AUDIT.json','DELIVERY_VERIFICATION.json'):
            z.write(RELEASE/name,name)
    with zipfile.ZipFile(bundle) as z:
        assert len([n for n in z.namelist() if n.endswith('.zip')])==5
    save(ROOT/'RELEASE_MANIFEST.json',{'bundle':str(bundle),'bundle_sha256':sha(bundle),'candidates':exact,'offline_inference_verified':True,'root_main_source_commit':'64284d467b68d701260e6de349a4193bfff2056b'})
    print(json.dumps({'bundle':str(bundle),'bundle_bytes':bundle.stat().st_size,'five_csv_exact':True,'parameter_reload_exact':True,'batch_checks':batch_checks},ensure_ascii=False))

if __name__=='__main__':main()
