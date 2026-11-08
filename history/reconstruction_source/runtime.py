from pathlib import Path
import os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'base16/round16_research_checkpoint'
sys.path.insert(0,str(BASE))
from setup16 import X,Y,XT,CTX,D,TEST
from model16 import Round16Regressor
from run_round15 import inner_oof
import joblib

def load_base():return joblib.load(BASE/'outputs/model16.joblib')

def refit_base(config):
    members=config.get('r16_ica_members')
    if members is not None:
        import round12_model
        from latent_ensemble import NativeLatentEnsemble
        original_latent=round12_model.LatentResidual
        round12_model.LatentResidual=lambda **kwargs:NativeLatentEnsemble(members,kwargs)
        try:model=Round16Regressor().fit(X,Y,CTX,inner_oof(X,Y))
        finally:round12_model.LatentResidual=original_latent
        model.refit_adjustments={'deflation_ica_members':members,'combination':'fixed equal average'}
        return model
    max_iter=config.get('r16_ica_max_iter')
    if max_iter is None:return Round16Regressor().fit(X,Y,CTX,inner_oof(X,Y))
    import latent_models
    original_constructor=latent_models.FastICA
    def configured_ica(*args,**kwargs):
        if kwargs.get('algorithm')=='deflation':kwargs['max_iter']=max_iter
        return original_constructor(*args,**kwargs)
    latent_models.FastICA=configured_ica
    try:
        model=Round16Regressor().fit(X,Y,CTX,inner_oof(X,Y))
    finally:
        latent_models.FastICA=original_constructor
    model.refit_adjustments={'deflation_ica_max_iter':max_iter}
    return model

