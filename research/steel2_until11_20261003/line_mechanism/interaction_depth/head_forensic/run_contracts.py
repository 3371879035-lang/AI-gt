"""Synthetic-only engineering contracts with a single pre-import resource gate."""
from pathlib import Path
import ast
import hashlib
import json
import sys
import tempfile
import types
from resource_gate import configure_single_thread,check_resources,write_json

HERE=Path(__file__).resolve().parent


def main():
    # Syntax contracts do not load NumPy/torch/scipy or inspect real artifacts.
    files=list(HERE.glob('*.py'))+list((HERE/'source_replay').glob('*.py'))
    for source in files:ast.parse(source.read_text('utf-8'),filename=str(source))
    configure_single_thread();gate=check_resources()
    if not gate['passed']:
        result=dict(status='DEFERRED_RESOURCE',resource_gate=gate,syntax_files_passed=len(files),
            numerical_contracts_executed=False,real_data_executed=False,tests=[],model_candidate=False)
        write_json(HERE/'ENGINEERING_STATUS.json',result)
        print(json.dumps(result,ensure_ascii=False));return
    import head_forensic as tool
    tool.packages()
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    tests=[]
    try:
        with threadpool_limits(limits=1):
            # A sentinel verifies old ordinary module namespace is untouched.
            old=sys.modules.get('model_common');sentinel=types.ModuleType('model_common')
            sys.modules['model_common']=sentinel
            try:
                graph,common=tool.load_replay()
                assert sys.modules['model_common'] is sentinel
            finally:
                if old is None:sys.modules.pop('model_common',None)
                else:sys.modules['model_common']=old
            tests.append('copied_source_hashes_and_private_import_namespace')
            names=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate',
                'humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff',
                'total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp',
                'pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
            rng=np.random.default_rng(17);x=rng.normal(size=(57,22));x[:,-1]=np.arange(len(x))%3
            prep=common.Preprocessor(x,names,8)
            mask=np.ones((2,22),dtype='float32');fields=[names[i] for i in prep.num_indices]+['spout_no']
            mask[1]=[float(v in graph.TIME_FIELDS) for v in fields]
            assert mask.sum(1).tolist()==[22.,10.]
            c={**graph.DEFAULTS,'fit_anchor':prep.transform(x).mean(0).tolist(),'target_field_mask':mask.tolist()}
            torch.manual_seed(11);net=graph.TensorANOVANet(prep.output_dim,c)
            model=graph.TensorANOVAModel(net,c,prep,np.array([500.,120.]),np.array([45.,12.]))
            original=model.predict(x);a,heads=tool.expand_basis(model,x)
            mapped=tool.physical_from_design(model,a,heads)
            assert max(abs(mapped-original).max(0))<1e-3
            assert a[0].shape==a[1].shape==(57,369)
            for field in np.flatnonzero(mask[1]==0):assert not a[1][:,1+field*16:1+(field+1)*16].any()
            tests.append('two_target_masks_original_physical_prediction_and_369_coordinate_expansion')
            varied=x.copy();varied[:,names.index('oxygen')]+=2.7
            assert np.array_equal(model.predict(varied)[:,1],original[:,1])
            assert np.max(abs(model.predict(varied)[:,0]-original[:,0]))>1e-6
            tests.append('masked_Time_field_does_not_enter_main_or_CP_products')
            factors=torch.tensor(rng.normal(scale=.1,size=(4,2,5,8)),dtype=torch.float32)
            import itertools
            for order in (2,3):
                brute=sum(torch.prod(factors[:,:,list(group),:],dim=-2) for group in itertools.combinations(range(5),order))
                assert torch.allclose(graph.distinct_interactions(factors,order),brute,atol=2e-8,rtol=2e-5)
            tests.append('pair_and_triple_elementary_symmetric_terms_equal_distinct_field_products')
            served=tool.installed_head_prediction(model,x,heads)
            assert np.array_equal(served,original) and np.array_equal(model.predict(x),original)
            candidate=[v.copy() for v in heads];candidate[0][0]+=.01;candidate[1][-1]*=1.3
            changed=tool.installed_head_prediction(model,x,candidate)
            assert np.isfinite(changed).all() and np.array_equal(model.predict(x),original)
            assert np.max(abs(changed-original))>0
            tests.append('original_float32_head_serving_control_and_restore_after_counterfactual')
            # Rank-deficient duplicated columns and exact zero columns must not
            # alter a fixed feature-space LAD solution or create penalty/rank tuning.
            z=np.linspace(-1,1,31);base=np.c_[np.ones(len(z)),z]
            repeated=np.c_[base,z,np.zeros(len(z)),np.ones(len(z))]
            y=500+45*(.2+.7*z)+np.sin(np.arange(len(z)))*2
            b0,p0,c0=tool.exact_lad(base,y,500.,45.)
            b1,p1,c1=tool.exact_lad(repeated,y,500.,45.)
            assert c0['numerical_column_rank']==c1['numerical_column_rank']==2
            assert abs(c0['fit_physical_WMAPE']-c1['fit_physical_WMAPE'])<1e-9
            assert np.max(abs(p0-p1))<1e-5
            assert c1['checks']['primal_dual_gap']<1e-7
            tests.append('duplicate_and_zero_basis_columns_preserve_LAD_with_primal_dual_certificate')
            scaled=2.5*y+120
            b2,p2,c2=tool.exact_lad(repeated,scaled,2.5*500+120,2.5*45)
            assert np.max(abs(p2-(2.5*p1+120)))<1e-5
            assert abs(c2['fit_physical_MAE']-2.5*c1['fit_physical_MAE'])<1e-5
            assert abs(c2['fit_physical_WMAPE']-abs(p2-scaled).sum()/scaled.sum())<1e-10
            tests.append('affine_physical_units_and_fit_denominator_remain_correct')
            # synthetic only; exercise lazy restricted label row extraction.
            with tempfile.TemporaryDirectory(prefix='synthetic_',dir=HERE) as temp:
                archive=Path(temp)/'synthetic.npz';labels=np.c_[np.arange(10)+500,np.arange(10)+120]
                labels=labels.astype(float);np.savez_compressed(archive,y=labels)
                selected=np.array([7,1,9,3],dtype=np.int64)
                assert np.array_equal(tool.fitted_labels_only(archive,selected),labels[selected])
                fortran_archive=Path(temp)/'synthetic_fortran.npz'
                np.savez_compressed(fortran_archive,y=np.asfortranarray(labels))
                assert np.array_equal(tool.fitted_labels_only(fortran_archive,selected),labels[selected])
                try:tool.fitted_labels_only(archive,np.array([1,1]))
                except ValueError:pass
                else:raise AssertionError('Duplicate label-row request accepted')
            tests.append('C_and_F_order_only_requested_synthetic_refit_label_rows_decoded_and_order_preserved')
        report=dict(status='PASS_SYNTHETIC_CONTRACTS',resource_gate=gate,syntax_files_passed=len(files),tests=tests,
            tests_passed=len(tests),numerical_contracts_executed=True,real_data_executed=False,
            no_model_package_loaded=True,real_optimization_gap_measured=False,model_candidate=False)
        write_json(HERE/'ENGINEERING_STATUS.json',report);print(json.dumps(report,ensure_ascii=False))
    except BaseException as error:
        report=dict(status='FAIL_SYNTHETIC_CONTRACTS',resource_gate=gate,tests_passed_before_failure=tests,
            error_type=type(error).__name__,error=str(error),real_data_executed=False)
        write_json(HERE/'ENGINEERING_STATUS.json',report);raise


if __name__=='__main__':main()
