"""Independent parameter checks and self-contained offline inference kit."""
from pathlib import Path
import json,hashlib,shutil,zipfile,subprocess,sys,importlib.metadata,socket
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    import infer_candidates as inf
    import importlib.util
    socket.socket=lambda *a,**kw: (_ for _ in ()).throw(RuntimeError('Network disabled during independent verification'))
    full=REPO/'research/t2_full_reproduction_20260930/clean_room_final/T2_model_reproduction'
    spec=importlib.util.spec_from_file_location('verification_t2',REPO/'research/overnight_20260930/canonical_source/runtime.py');rt=importlib.util.module_from_spec(spec);spec.loader.exec_module(rt)
    query=rt.read_frame(full/'data','test')
    exact=[]
    for job in read(ROOT/'FROZEN_SELECTION.json')['jobs']:
        loaded=inf.predict_member(ROOT/'models'/f'{job["id"]}.pt',query)
        initial=np.load(ROOT/'fit_reports'/f'{job["id"]}_initial_prediction.npy')
        assert np.array_equal(loaded,initial),job['id']
        exact.append({'job':job['id'],'parameter_reload_exact':True,'max_absolute_difference':float(np.max(abs(loaded-initial)))})
    index=read(ROOT/'CANDIDATE_INDEX.json')
    # Keep deliverables outside research ledgers, preserving the original DS workspace.
    release=REPO/'releases/five_candidates_20260930';release.mkdir(parents=True,exist_ok=True)
    for candidate in index['candidates']:
        src=Path(candidate['zip']);out=release/candidate['candidate'];out.mkdir(exist_ok=True)
        dst=out/src.name;shutil.copy2(src,dst)
        with zipfile.ZipFile(dst) as z:
            assert z.namelist()==['result.csv']
            import io
            frame=pd.read_csv(io.BytesIO(z.read('result.csv')),dtype={'sample_id':str})
            assert frame.shape==(322,3) and frame.sample_id.tolist()==query.sample_id.astype(str).tolist()
            assert list(frame.columns)==['sample_id','pred_tap_iron','pred_tap_time_len']
            assert np.isfinite(frame.iloc[:,1:].to_numpy()).all() and (frame.iloc[:,1:].to_numpy()>0).all()
        assert sha(dst)==candidate['zip_sha256'];candidate['download_zip']=str(dst)
    kit=release/'MODEL_REPRODUCTION';kit.mkdir(exist_ok=True)
    for sub in ('models','source'):shutil.copytree(ROOT/sub,kit/sub,dirs_exist_ok=True)
    t2=kit/'t2';t2.mkdir(exist_ok=True)
    shutil.copytree(full/'models',t2/'models',dirs_exist_ok=True)
    canonical=REPO/'research/overnight_20260930/canonical_source'
    shutil.copytree(canonical/'source',t2/'source',dirs_exist_ok=True)
    shutil.copy2(canonical/'runtime.py',t2/'runtime.py')
    shutil.copy2(ROOT/'FROZEN_SELECTION.json',kit/'FROZEN_SELECTION.json')
    text=(ROOT/'infer_candidates.py').read_text('utf-8')
    text=text.replace("REPO/'research/overnight_20260930/canonical_source/runtime.py'","ROOT/'t2/runtime.py'")
    text=text.replace("full=REPO/'research/t2_full_reproduction_20260930/clean_room_final/T2_model_reproduction'","full=ROOT/'t2'")
    text=text.replace("frame=rt.read_frame(full/'data','test');", "data=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'data'\n    frame=rt.read_frame(data,'test');")
    (kit/'run.py').write_text(text,encoding='utf-8')
    versions={n:importlib.metadata.version(n) for n in ('numpy','pandas','scipy','scikit-learn','torch','joblib','threadpoolctl')}
    (kit/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items())+'\n',encoding='utf-8')
    manifest={p.relative_to(kit).as_posix():sha(p) for p in kit.rglob('*') if p.is_file()}
    save(kit/'PARAMETER_MANIFEST.json',manifest)
    (kit/'README.txt').write_text('离线模型推理套件\n命令：D:\\python\\python.exe -X utf8 -B run.py 官方测试CSV所在目录\n输入目录只需 test_samples.csv、test_features.csv，不得含测试标签。\n输出 packages/ 下五份 result.csv 与结果ZIP。\n本套件使用实际神经网络参数、预处理参数及T2祖先模型，不读取冻结测试预测数组。\n第一份的校正量来自训练期折外预测；不使用整批测试预测统计量。\n重建模型不是原始DeepSeek预测数组的字节副本，原始候选哈希不可沿用。\n只有本机离线复现证据，未取得官方新评分或资格认定。\n',encoding='utf-8')
    verification={'new_process_parameter_reload_checks':exact,'all_25_exact':True,'schema_checks_for_five':True,'official_data_update_origin_documentation_pending':True,'environment':versions,'independent_kit_test_pending':True}
    save(ROOT/'DELIVERY_VERIFICATION.json',verification)
    save(release/'CANDIDATE_INDEX.json',index)
    save(release/'AUDIT.json',read(ROOT/'AUDIT.json'))
    (release/'README.txt').write_text('五份复赛风险候选，2026-09-30\n\n建议顺序：01训练期校正W07b，02四层深网络，03窄三层网络，04Huber目标，05较大内部验证比例。\n五个子目录中各有 求放过_bf_tap_predict_round2.zip，包内只有result.csv。每次只上传其中一份。\n这些都是未获得新官方评分的重建模型，不能用原始世界或旧包的分数替代。\n没有以“本地必须超过T2”为条件淘汰风险路线。比较只使用匹配本地父版本。\n预测单位为吨、分钟，报告中的历史s标记已纠正。\n原始443条账本有367个不同世界名；其多层重新分组不是新的独立留出验证，不能据此宣称搜索已到顶。\n数据版本的官方更新出处文件尚待补齐；本次核对确认代码只使用给定训练标签与合法形式的测试特征，无法代替组委会的资格认定。\nMODEL_REPRODUCTION 为完整参数推理套件；不要作为结果ZIP上传。\n',encoding='utf-8')
    print(json.dumps({'checks':len(exact),'release':str(release),'model_kit_files':len(manifest),'model_kit_bytes':sum(p.stat().st_size for p in kit.rglob('*') if p.is_file())},ensure_ascii=False))

if __name__=='__main__':main()
