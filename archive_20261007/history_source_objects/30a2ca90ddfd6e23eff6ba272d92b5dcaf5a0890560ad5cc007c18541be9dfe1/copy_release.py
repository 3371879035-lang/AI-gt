"""Exact approved E215 copy, no inference/fit/model or data decoding."""
import pathlib,hashlib,json,zipfile,csv,io,decimal,shutil
P=pathlib.Path(__file__).resolve().parent;ROOT=P.parents[1];DEST=ROOT/'releases/diagnostic_E215';OLD=pathlib.Path('D:/AI+钢铁2/research/20261002_until22')
ZIPHASH='bfb3c963b2db27db475abe023db40ebefed77485e403c067c906c95394661098';CSVHASH='c006fdaedbe9949173a2a18a00570b2a3102559944c40bcc1b272ce16aabc795'
SOURCE=OLD/'user_requested_more_candidates/packages/E215_IndividualExpertSupervision/求放过_bf_tap_predict_round2.zip'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inspect(p):
    with zipfile.ZipFile(p) as z:
        assert z.namelist()==['result.csv'] and z.testzip() is None
        raw=z.read('result.csv');r=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    assert len(r)==322 and set(r[0])=={'sample_id','pred_tap_iron','pred_tap_time_len'}
    ids=[q['sample_id'] for q in r];assert len(set(ids))==322
    for q in r:
        for k in ('pred_tap_iron','pred_tap_time_len'):
            d=decimal.Decimal(q[k]);assert d.is_finite() and d>0
    return raw,r,ids
assert sha(SOURCE)==ZIPHASH;raw,rows,ids=inspect(SOURCE);assert hashlib.sha256(raw).hexdigest()==CSVHASH
comparisons={}
for name,p in [('E235',OLD/'user_requested_E235/package/求放过_bf_tap_predict_round2.zip'),('E217',OLD/'user_requested_more_candidates/packages/E217_CorrectedPooledControl/求放过_bf_tap_predict_round2.zip')]:
    other,rr,ii=inspect(p);assert ids==ii
    assert all(decimal.Decimal(a['pred_tap_iron'])==decimal.Decimal(b['pred_tap_iron']) for a,b in zip(rows,rr))
    assert any(decimal.Decimal(a['pred_tap_time_len'])!=decimal.Decimal(b['pred_tap_time_len']) for a,b in zip(rows,rr))
    comparisons[name]=dict(zip_sha256=sha(p),csv_sha256=hashlib.sha256(other).hexdigest(),id_order_equal=True,Iron_exact=True,Time_different=True)
DEST.mkdir(parents=True,exist_ok=True)
def exact_file(path,body):
    if path.exists():
        if path.read_bytes()!=body:raise RuntimeError('Refuse overwrite '+str(path))
    else:
        with path.open('xb') as f:f.write(body)
exact_file(DEST/SOURCE.name,SOURCE.read_bytes())
for name in ('TICKET_PROTOCOL.md','PROVENANCE.json','MODEL_DECISION.md'):exact_file(DEST/name,(P/name).read_bytes())
readme='''E215 单张诊断提交包（人工提交）

唯一推荐提交文件：求放过_bf_tap_predict_round2.zip。原包逐字节复制，未训练、未推理、未改CSV。仅包含result.csv，322个唯一ID，预测有限且为正，ID顺序与E235/E217一致；Iron逐行精确相同，Time确实不同。

ZIP SHA256：'''+ZIPHASH+'''
CSV SHA256：'''+CSVHASH+'''

诊断问题：固定Iron与同一官方样本版本下，局部三折平均E217(+0.001861554)高于E215(+0.000982568)的部署配方排序，是否迁移到官方Time指标？E217已有官方96.5084，E235最强已知96.5136；本包E215尚无该档案中的官方回执。先核用户实际历史，若已提交相同内容，只分析已有回执，不重复提交。

原来源：D:\\AI+钢铁2\\research\\20261002_until22\\user_requested_more_candidates\\packages\\E215_IndividualExpertSupervision\\求放过_bf_tap_predict_round2.zip
原训练源：snapshots/c6626b341ca6d97d51ef/member_objective.py；冻结source_hash c6626b341ca6d97d51ef6438184ac1a6e984125ec903322e89ca3695e251a6ff。实际部署绑定MORE_DEPLOYMENT_FREEZE.json、MORE_ARTIFACT_MANIFEST.json及E215_FULL_REFIT证据，不使用复制遗留的E235 DEPLOYMENT_FREEZE。
E215：objective=members，13个合法full-training专家，body不冻结，seed261002，learning_rate0.0003。原inner epochs1/37/57的中位数37，固定37epoch在全部2754官方训练行自身refit；serving仍使用共同Iron父模型。E217同源pooled目标，inner1/0/3中位数1，固定1epoch。因此该票比较冻结recipe排序，不能把区别只归因于loss：37vs1时钟构成混杂。

只人工提交上述ZIP一次；不保证提升，不承诺96.52。保留原回执的split、322样本数、Iron/Time WMAPE、score、显示精度与本ZIP/CSV哈希。Iron报告若偏离已有同列0.035057，或split/样本数改变，先暂停解释并查包关联/评测版本。
E215比E217好：该配对局部排序发生反转；更差：该配对同向；精度内相同：本票无法区分。都不能唯一识别loss、full-refit失配、噪声或每行误差。共享answer_sha不是预测哈希。反馈仅归档及宏观方向诊断，不能入训练、epoch、权重、校准、奖励或隐藏标签逆推。不自动上传、不追加扰动票据。完整边界见TICKET_PROTOCOL.md。
'''
exact_file(DEST/'README.txt',readme.encode('utf-8'))
verification=dict(status='EXACT_EXISTING_PACKAGE_COPY_VERIFIED',source=str(SOURCE),destination=str(DEST/SOURCE.name),zip_sha256=ZIPHASH,csv_sha256=CSVHASH,rows=322,unique_ids=True,finite_positive=True,comparisons=comparisons,fits=0,inference_calls=0,model_or_official_data_deserialization=False,predictions_mutated=False,human_submission_only=True,private_rows_published=False)
exact_file(DEST/'VERIFICATION.json',(json.dumps(verification,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
manifest={q.name:sha(q) for q in sorted(DEST.iterdir()) if q.is_file() and q.name!='MANIFEST.json'}
exact_file(DEST/'MANIFEST.json',(json.dumps(dict(status='EXACT_DIAGNOSTIC_RELEASE',files=manifest),ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
assert sha(SOURCE)==ZIPHASH and sha(DEST/SOURCE.name)==ZIPHASH
print(json.dumps(verification,ensure_ascii=False,indent=2))
