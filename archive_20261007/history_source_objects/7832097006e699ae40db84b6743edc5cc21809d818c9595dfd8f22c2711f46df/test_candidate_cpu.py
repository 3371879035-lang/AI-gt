"""Bounded synthetic math, ordinary-MAE oracle, saved decoder and fresh resume.

This is engineering evidence, not research training or a future model score.
CPU synthetic updates: P/C/J main3=9, fresh replay3each=3, oracle1=1 =>13.
Prospective actual CUDA engineering is separately bounded to9, not run here.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import torch
from coefficient_model import CoefficientModel,coefficient_penalties,physical_loss
from candidate_contract import PROPOSAL_SHA,source_hashes,file_sha,validate_binding
from candidate_engine import CandidateEngine,SavedDecoder,make_optimizer,digest,cpu_tree

ROOT=Path(__file__).resolve().parent
PROPOSAL=ROOT.parent/'MODEL_SELECTED_POST_WARM_PROPOSAL_v3.json'


def binding(arm,origin=0,end=3):
    return dict(schema='coefficient_candidate_job_v2',mode='engineering_cpu_synthetic',scope_kind='synthetic',
        scope_id='tiny_synthetic_v1',arm=arm,from_step=origin,to_step=end,seed=731,
        proposal=dict(path=str(PROPOSAL),sha256=PROPOSAL_SHA),source_hashes=source_hashes(ROOT),
        FIT_features=None,FIT_targets=None,ordered_FIT_ids=None)


def synthetic():
    gen=torch.Generator(device='cpu').manual_seed(49)
    x=torch.randn((8,22),generator=gen,dtype=torch.float64);x[:,0]=3.;x[:,21]=torch.arange(8)%2
    y=torch.stack((15.+.4*x[:,1]-.2*x[:,2],31.+.6*x[:,3]+.1*x[:,4].square()),1)
    return x,y


def child_resume(input_path,output_path):
    torch.set_num_threads(1);pack=torch.load(input_path,map_location='cpu',weights_only=True)
    b=binding(pack['checkpoint']['immutable']['arm'],2,3);e=CandidateEngine(b,pack['x'],pack['y'],'cpu',ROOT);e.restore(pack['checkpoint'])
    restored=digest(e.computational_state());event=e.update()
    result=dict(restored_digest=restored,next_batch=event['batch_indices_sha256'],next_state=digest(e.computational_state()),
        actual_CPU_synthetic_updates=1,CUDA_initialized=torch.cuda.is_initialized())
    Path(output_path).write_text(json.dumps(result),encoding='utf-8')


def run(outdir):
    torch.set_num_threads(1);started=time.perf_counter();x,y=synthetic();checks=[];updates=0
    def passed(name):checks.append(dict(name=name,passed=True))
    # Exact argument exclusivity and allocation; neither a half FIT pair nor a
    # saved-statistic plus partial FIT pair may silently pass.
    m=CoefficientModel(x,y);stats=m.statistic_state()
    for kwargs in [dict(fit_x=x),dict(fit_y=y),dict(statistics=stats,fit_x=x),dict(statistics=stats,fit_y=y),dict(statistics=stats,fit_x=x,fit_y=y)]:
        try:CoefficientModel(**kwargs)
        except ValueError:continue
        raise AssertionError('Partial/dual initialization accepted')
    assert sum(p.numel() for p in m.parameters())==25678
    assert torch.equal(m(x),m.units*m.log_base.exp()+torch.zeros((len(x),2),dtype=torch.float64))
    assert bool(m.constant[0]) and float(m.scale[0])==1.
    passed('exact_constructor_exclusivity_allocation_initial_function_constant_chart')
    # Independent analytic linear and quadratic coefficients. This verifies
    # nonzero useful slopes survive matching and theta subtraction stays live.
    z=torch.linspace(-.8,.9,4*21,dtype=torch.float64).reshape(4,21).requires_grad_(True)
    a=torch.linspace(.2,.7,42,dtype=torch.float64).reshape(2,21).requires_grad_(True)
    theta=a[None].expand(4,-1,-1);g=(theta*z[:,None]).sum(2)
    match,zero,jac=coefficient_penalties(z,theta,g)
    assert float(match)==0. and float(zero)>0 and torch.equal(jac,theta)
    theta=a[None]*z[:,None];g=(theta*z[:,None]).sum(2)
    match,zero,jac=coefficient_penalties(z,theta,g)
    expected=(a[None]*z[:,None]).square().mean()
    assert torch.allclose(match,expected,rtol=1e-13,atol=1e-14)
    assert torch.allclose(zero,4*expected,rtol=1e-13,atol=1e-14)
    ga=torch.autograd.grad(match,a,retain_graph=True)[0]
    expected_gradient=2*a*z.square().mean(0)[None]/42
    assert torch.allclose(ga,expected_gradient,rtol=1e-12,atol=1e-14)
    eps=1e-6;a_plus=a.detach().clone();a_minus=a.detach().clone();a_plus[0,3]+=eps;a_minus[0,3]-=eps
    fd=((a_plus[None]*z.detach()[:,None]).square().mean()-(a_minus[None]*z.detach()[:,None]).square().mean())/(2*eps)
    assert torch.allclose(fd,ga[0,3],rtol=1e-7,atol=1e-10)
    passed('independent_linear_quadratic_Jacobian_and_parameter_gradient_non_detached_theta')
    # Show why an input-dependent intercept would make the stated risk vacuous.
    q=z.square().sum(1);dq=2*z;free_intercept=q-(dq*z).sum(1)
    assert torch.allclose(free_intercept+(dq*z).sum(1),q)
    assert not any('contextual_intercept' in n for n,_ in m.named_parameters())
    assert m.category_intercepts.shape==(2,2)
    passed('forbidden_contextual_intercept_vacuity_and_fixed_global_intercepts')
    engines={a:CandidateEngine(binding(a),x,y,'cpu',ROOT) for a in ('P','C','J')}
    initial={a:e.snapshot() for a,e in engines.items()}
    for key in ('model','optimizer','RNG','row_generator'):
        assert len({digest(v['computational_state'][key]) for v in initial.values()})==1
    passed('same_allocation_model_optimizer_globalRNG_rowgenerator_start')
    # Independent plain MAE implementation has no input-gradient or matching path.
    p=engines['P'];oracle=copy.deepcopy(p.model);opt=make_optimizer(oracle)
    gen=torch.Generator(device='cpu');gen.set_state(p.row_generator.get_state())
    idx=torch.randint(len(x),(128,),generator=gen)
    opt.zero_grad(set_to_none=True);oracle_loss=physical_loss(oracle(x[idx]),y[idx],oracle.units);oracle_loss.backward()
    torch.nn.utils.clip_grad_norm_(oracle.parameters(),5.);opt.step();updates+=1
    events={};saved_first={};saved_second={}
    for arm,e in engines.items():
        events[arm]=[e.update()];saved_first[arm]=e.snapshot()
        events[arm].append(e.update());updates+=2;saved_second[arm]=e.snapshot()
        assert events[arm][0]['gradient_groups_before_clip']['encoder']==0.
        assert events[arm][1]['gradient_groups_before_clip']['encoder']>0.
        assert events[arm][0]['gradient_groups_before_clip']['coefficient_head']>0.
    assert digest(saved_first['P']['computational_state']['model'])==digest(oracle.state_dict())
    assert digest(saved_first['P']['computational_state']['optimizer'])==digest(cpu_tree(opt.state_dict()))
    assert events['P'][0]['batch_indices_sha256']==digest(idx)
    assert events['P'][0]['physical_loss']==float(oracle_loss)
    passed('lambda0_independent_plain_MAE_batch_gradient_clipped_AdamW_step_exact')
    for i in range(2):assert len({events[a][i]['batch_indices_sha256'] for a in ('P','C','J')})==1
    passed('same_batch_stream_and_per_step_zero_then_nonzero_encoder_gradients')
    for arm,e in engines.items():
        snap2=saved_second[arm];s=e.optimizer.state
        assert any(bool(s[p]['exp_avg'].abs().sum()>0) for p in e.model.encoder.parameters())
        assert any(bool(s[p]['exp_avg'].abs().sum()>0) for p in e.model.coefficient_head.parameters())
        event3=e.update();updates+=1;next_digest=digest(e.computational_state())
        with tempfile.TemporaryDirectory(prefix='coefficient_synthetic_') as temp:
            inp=Path(temp)/'resume.pt';out=Path(temp)/'resume.json'
            torch.save(dict(checkpoint=snap2,x=x,y=y),inp)
            proc=subprocess.run([r'D:\python\python.exe','-X','utf8','-B',str(Path(__file__).resolve()),'--resume-input',str(inp),'--resume-output',str(out)],capture_output=True,text=True,encoding='utf-8',timeout=90)
            assert proc.returncode==0,proc.stderr
            result=json.loads(out.read_text(encoding='utf-8'));updates+=result['actual_CPU_synthetic_updates']
            assert result['restored_digest']==digest(snap2['computational_state'])
            assert result['next_batch']==event3['batch_indices_sha256'] and result['next_state']==next_digest
            assert not result['CUDA_initialized']
    passed('freshprocess_nonzero_encoder_head_moments_allRNG_nextbatch_nextstep_exact')
    for arm,e in engines.items():
        snapshot=e.snapshot();decoder=SavedDecoder(snapshot,'cpu',ROOT,dict(scope_id=e.binding['scope_id'],scope_kind='synthetic',arm=arm))
        expected=e.predict(x);actual=decoder.predict(x)
        assert torch.equal(expected,actual)
        assert torch.allclose(decoder.predict(x,batch_size=1),actual,rtol=1e-6,atol=1e-8)
        before=digest(e.computational_state());stats=e.fit_statistics();assert digest(e.computational_state())==before
        assert all(stats[k]>=0 for k in ('R_match','R_zero','theta_RMS','preclip_log_Jacobian_RMS'))
    passed('allarms_saved_decoder_samecall_exact_querygroup_tolerance_and_FIT_no_mutation')
    bad=binding('C');bad['query_truth']='forbidden'
    try:validate_binding(bad,ROOT)
    except ValueError:pass
    else:raise AssertionError('Private query truth accepted')
    bad=binding('C');bad['mode']='scientific_fold';bad['scope_kind']='fold';bad['to_step']=500
    try:validate_binding(bad,ROOT)
    except (ValueError,TypeError):pass
    else:raise AssertionError('Science without actual Root gates accepted')
    assert not torch.cuda.is_initialized()
    passed('closed_FIT_only_schema_and_missing_scientific_admission_failclosed_CPU_noCUDA')
    receipt=dict(schema='coefficient_CPU_engineering_gate_v1',passed=True,proposal_sha256=PROPOSAL_SHA,
        source_hashes=source_hashes(ROOT),test_count=len(checks),checks=checks,
        CPU_synthetic_engineering_updates=updates,actual_FIT_updates=0,CUDA_updates=0,scientific_updates=0,
        CUDA_initialized=False,elapsed_seconds=time.perf_counter()-started,
        fresh_process_restoration=True,not_scientific_metric=True,not_launch_admission=True)
    outdir.mkdir(parents=True,exist_ok=True);path=outdir/'CPU_ENGINEERING_RECEIPT.json'
    path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=True,tests=len(checks),synthetic_updates=updates,path=str(path),sha256=file_sha(path))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--outdir');parser.add_argument('--resume-input');parser.add_argument('--resume-output');args=parser.parse_args()
    if args.resume_input:child_resume(args.resume_input,args.resume_output)
    else:run(Path(args.outdir or str(ROOT.parent/'CPU_engineering_v1')))
