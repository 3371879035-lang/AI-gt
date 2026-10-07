from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_26.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    ids=('E304_FullAGOPLogFeatureMachine','E305_DiagonalAGOPLogControl','E306_IdentityMetricLogControl',
      'E307_FullAGOPPhysicalControl','E308_FullAGOPOOFResidual')
    observed=[];new=[];lookup={};controls=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold);lookup[eid,fold]=(v,a);new.append(v['job_id'])
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]):raise ValueError('Time-only changed Iron')
            if v['selected_settings']['epochs']==0 and eid==ids[-1] and not np.array_equal(a['pred'],a['parent']):raise ValueError('Residualzero differs from parent')
            row['stages']=[];e=v['selected_settings']['epochs']
            for stage in ('selection','refit'):
                q=c[stage]
                for t in q:
                    if t.get('linear_solve_relative_residual',0)>1e-7:raise ValueError('Invalid linear solve')
                    if min(t.get('numerical_metric_eigenvalues',[0]))< -1e-8:raise ValueError('Invalid metric PSD')
                row['stages'].append(dict(stage=stage,curves=q,chosen=q[e],solves_valid=True,metrics_PSD=True))
            observed.append(row)
    for fold in ('dev0','dev1','dev2'):
        v,a=lookup[ids[0],fold]
        for eid in ids[1:4]:
            b,ba=lookup[eid,fold];controls.append(dict(fold=fold,experiment=ids[0],**contrast(v,b,a,ba)))
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),batch=26,status='COMPLETE:15of15',observed=observed,exact_controls=controls,
      findings=[
       'GlobalfullAGOPlog beats exactfixedidentityKRR on3/3 by.152680/.142698/.211538points, but losesdiagonalAGOP3/3 by.311734/.291227/.335571. Featuremetric really activates(offdiag~2.47-2.61), so not a dormant implementation. Learnedcoupled directions are less transferable than learnedfieldscales for this recipe.',
       'FullAGOP still losesW07 .965197/1.041833/1.129249, diagonal .653463/.750606/.793678, identity1.117877/1.184532/1.340787. Fullnumericmetric has one dominanteigenvalue~2.85-3.01 and manytiny; later metricmovementshrinks while innerMAEworsens. All directarms selectiteration2 (identity1). Not a reason to rotateiterations/ridge/bandwidth without a newmechanism.',
       'FullAGOP outerfitMAE .82-.95s versusquery7.17-7.56s; identityfit .22-.26s/query7.53-8.10s. Exactnearinterpolation and learnedgradientgeometry failgeneralization. Choleskysolves are accurate~1e-14-1e-13 andmetricPSD holds. Implementationworks doesnot imply predictiveeffect. Logbeatsphysicalfull3/3 by.005901/.019590/.028182 but bothloseparentmaterially.',
       'LawfulOOFresidual chooses0/0/0 and EXACTparentallfolds. In-fitresidualMAEfalls~.16-.34s but innervalidation is worsefromfirstkernel solve onward; allpositivequerydelta claimswouldbe false. No candidate from batch26.',
       'Nextmechanism changes representation and permittedfeaturemixing, not thiskernelpenalty. PrimaryExcelFormer source uses nonlinear tanh-gated tokens/feedforward, attenuatedinitialization andtriangularfeatureattention. Rebuild Time-feature informationranking insidecurrentfit; compare semi-permeable versusfullattention and canonical-order masks with identicallyinitializedweights. Retain truejointlatent/responsePC and its exactno-inference control. No artificial sampletime or claim fullExcelFormer.'
      ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
          near_interpolation_not_generalization=True,full_xRFM=False)))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(reviewed=len(ledger),new=len(new),controls=[v['delta'] for v in controls])))

if __name__=='__main__':main()
