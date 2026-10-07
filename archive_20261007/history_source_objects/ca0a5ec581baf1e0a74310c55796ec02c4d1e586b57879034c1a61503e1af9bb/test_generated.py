"""Generated algebra and exclusion checks; no true arrays or learner imports."""
import json,pathlib,sys
sys.dont_write_bytecode=True
from origin_sensitivity import summarize

def run():
    count=0
    def check(v):
        nonlocal count
        if not v:raise AssertionError('Generated contract')
        count+=1
    def base(**kw):
        d=dict(parent=[10.,20.],alternate_parent=[12.,17.],frozen_raw_time=[11.,18.],beta=[.5,-.25],original_fit_or_query_ids=[1,2],alternate_teacher_fit_ids=[[3,4],[1,3]],alternate_calibration_fit_ids=[[3],[1]],groups=['A','B'])
        d.update(kw);return summarize(**d)
    r=base();s=r['overall']
    check(s['raw_correction_origin_change_meanabs_min']==.875)
    check(s['served_output_change_meanabs_min']==2.625)
    check(s['served_correction_origin_change_meanabs_min']==.875)
    check(s['clipping_interaction_meanabs_min']==0.)
    check(len(r['by_declared_X_group'])==2)
    z=base(beta=[0.,0.])['overall'];check(z['raw_correction_origin_change_meanabs_min']==0.)
    check(z['served_output_change_meanabs_min']==2.5)
    same=base(alternate_parent=[10.,20.])['overall'];check(same['served_output_change_meanabs_min']==0.)
    clipped=base(parent=[1.,2.],alternate_parent=[2.,1.],frozen_raw_time=[-1.,2.],beta=[0.,0.])['overall']
    check(clipped['original_clipped_rows']==1);check(clipped['clipping_interaction_meanabs_min']>0.)
    for args in (dict(alternate_teacher_fit_ids=[[1],[3]]),dict(alternate_calibration_fit_ids=[[1],[3]]),dict(parent=[0.,2.]),dict(beta=[float('nan'),0.]),dict(original_fit_or_query_ids=[1,1]),dict(groups=['A']),dict(groups=[1,'1']),dict(frozen_raw_time=[1.]),dict(floor=0.),dict(beta=[1e308,1e308])):
        try:base(**args)
        except ValueError:count+=1
        else:raise AssertionError('Invalid input accepted')
    try:summarize(truth=[1.])
    except TypeError:count+=1
    else:raise AssertionError('Target input accepted')
    check(r['targets_accepted'] is False and r['new_fits']==0 and r['official_reward'] is False)
    check('math' in sys.modules and 'torch' not in sys.modules and 'numpy' not in sys.modules)
    return dict(status='GENERATED_ONLY_PASS',checks=count,official_data_read=False,actual_fits=0,model_loads=0,source_scope='Scalar algebra plus own-row exclusion; caller provenance not independently proved')

if __name__=='__main__':
    p=pathlib.Path(__file__).resolve().parent
    (p/'GENERATED_REPORT.json').write_text(json.dumps(run(),indent=2)+'\n',encoding='utf-8')
