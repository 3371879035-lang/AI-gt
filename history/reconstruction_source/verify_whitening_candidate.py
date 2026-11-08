"""Verify completed recovery fits and keep the accepted and rejected evidence."""
from pathlib import Path
from decimal import Decimal
import argparse,csv,json,shutil

if __name__=='__main__':
    root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,default=root/'whitening_refit')
    parser.add_argument('--repeat',type=Path,default=root/'whitening_refit_repeat');args=parser.parse_args()
    directory=args.directory;project=Path(__file__).resolve().parent
    p=directory/'result.csv';repeated=args.repeat/'result.csv';reload=directory/'reloaded.csv'
    assert p.read_bytes()==repeated.read_bytes()==reload.read_bytes()
    def read(path):
        with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))[1:]
    actual=read(p);original=read(project/'reference_c17.csv')
    assert [r[0] for r in actual]==[r[0] for r in original]
    differences=[[abs(Decimal(a[j])-Decimal(b[j])) for a,b in zip(actual,original)] for j in [1,2]]
    mean=[sum(d)/len(d) for d in differences];maximum=[max(d) for d in differences]
    report=dict(rows=len(actual),independent_training_identical_bytes=True,reload_identical_bytes=True,
        original_identical_bytes=p.read_bytes()==(project/'reference_c17.csv').read_bytes(),
        mean_difference_csv_units=[str(v) for v in mean],maximum_difference_csv_units=[str(v) for v in maximum],
        mean_time_difference_seconds=str(mean[1]*60),maximum_time_difference_seconds=str(maximum[1]*60),
        exact_values_by_column=[sum(v==0 for v in d) for d in differences],
        base='Saved original R16; all three R17 modules refitted from original training labels.',
        parameter_source='Numerical formula parameters inferred from CSV residual diagnosis and training records; not confirmed by original source.',
        original_csv_read_during_fit=False,recovered_direction_vectors_used=False)
    (directory/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
    formula=json.loads((directory/'training.json').read_text('utf-8'))['formula_settings']
    (directory/'formula_settings.json').write_text(json.dumps(formula,indent=2),'utf-8')
    snapshot=directory/'source_snapshot';snapshot.mkdir()
    for name in ['check_identified_formula.py','fit_whitening_candidate.py','predict_round17.py','verify_whitening_candidate.py']:
        shutil.copy2(project/name,snapshot/name)
    findings=dict(fixed=['Saved R16 baseline','12 native response coordinates','seed170104','three starts per stage','17/25/23 stopping steps'],
        tested_without_explaining_gap=['Windows versus Linux at matching library versions','Precomputed projection versus per-call solve',
            'Four equivalent gradient evaluation orders','Centered covariance alternatives','Six finite-gradient configurations'],
        isolated='Remaining time error resides in the cubic module when compared with the previously recovered diagnostic function.',
        new_candidate=report,next_unresolved=['Verify remaining whitening and optimization conventions against original records',
            'Eliminate remaining iron differences at 10 decimal places','Cold R16 retraining drift remains separate'],
        previous_candidates_preserved=True)
    (directory/'findings.json').write_text(json.dumps(findings,ensure_ascii=False,indent=2),'utf-8')
    (directory/'恢复说明.txt').write_text(
        '本候选按照“先用原CSV诊断训练方法，再用原训练标签独立重训”的路线产生。\n'
        '固定现存正确R16，重新训练三个R17模块。随机种子170104，三个方向停止步数17/25/23。\n'
        '数值公式参数由原CSV残差和历史训练记录诊断推定，尚未从原源码或原JSON确认这些参数的历史值。\n'
        '训练没有读取原CSV，也没有使用反推得到的方向向量。\n'
        f'548行铁量平均差{mean[0]}吨，最大差{maximum[0]}吨。\n'
        f'548行时长平均差{mean[1]*60}秒，最大差{maximum[1]*60}秒。\n'
        f'两列按原10位小数完全一致的数量分别为{report["exact_values_by_column"]}，尚未全部一致。\n'
        '重复训练和独立重载预测产生相同的CSV字节。\n'
        '完整逐行差值见comparison.csv，训练过程参数见training.json，核对结果见verification.json。\n'
        '此前候选全部保留。\n','utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
