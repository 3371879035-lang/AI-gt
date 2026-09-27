import json,hashlib,datetime,copy
from pathlib import Path
root=Path(__file__).resolve().parent
results=json.loads((root/'recursive_round/RESULTS.json').read_text())
lookup={r['id']:r for r in results}

def proposal(i,island,parent,rationale,**recipe):
    default=dict(family='teacher_calibration',teacher_kind='v16_components',calibration_mode='affine_lad',calibration_penalty=.001,target='raw',representation='standard',depth=0,width=64,epochs=120,ridge=10.,mix=.25,target_scope='both')
    default.update(recipe)
    return dict(id=i,island=island,desired_parent_id=parent,based_on_node_ids=[parent] if parent else [],recipe=default,rationale=rationale)
ps=[
 proposal('feedback-iron-specialist','exploitation','search_00debacbe946f0','Observed +0.003386 Iron and -0.011595 Time. Preserve its learned Iron function, do not reject the specialist on total loss.',target_scope='iron',mix=.5),
 proposal('feedback-full-teacher-Time-bias','time_reboot','cal:full_bias_log','Low-dimensional log bias had much smaller validation cost than contextual models; evaluate the isolated Time branch without claiming positive prior evidence.',teacher_kind='v20y_full',calibration_mode='bias_lad',calibration_penalty=0.,target='log',target_scope='time',mix=.25),
 proposal('feedback-attention-regularized','fresh_origin',None,'The current RFF and local independent roots performed poorly. Re-open feature interaction learning with stronger fixed weight decay and modest capacity; unexecuted, not predicted to win.',family='feature_attention',teacher_kind='spline',target='log',depth=0,width=64,epochs=120,ridge=10.,mix=1.),
 proposal('feedback-spline-regularized-depth','representation','search_ed777c511f9444','Pressure-expanded full replacement was poor. Remove pressure expansion and explore deeper standard-coordinate spline basis under the same regularization.',family='spline_interactions',teacher_kind='spline',target='log',representation='standard',depth=2,width=128,ridge=10.,mix=.25),
 proposal('feedback-sparse-history-correction','history_teacher','search_00debacbe946f0','Context corrections overfit in this finite panel; test stronger sparse residual correction rather than assuming all context structure fails.',calibration_mode='context_lad',calibration_penalty=.01,target='log',target_scope='time',mix=.25),
 proposal('feedback-residual-raw-coordinates','revival','search_50816735d7fc4f','Latent neural correction was negative. Change residual target back to original scale and isolate Time while retaining actual fixed-depth training.',family='residual_mlp',teacher_kind='v16_components',target='raw',depth=0,width=64,epochs=120,ridge=10.,mix=.25,target_scope='time')]
out=dict(created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),author='current ChatGPT LLM after reading completed development results; no external agent/API calls',basis_sha256=hashlib.sha256((root/'recursive_round/RESULTS.json').read_bytes()).hexdigest(),confirmation_results_read=False,observations=[dict(id=r['id'],recipe=r['recipe'],outcome=r['outcome']) for r in results],proposals=ps,execution_status='candidate programs for post-execution redream only; no new outcome inferred')
(root/'AGENT_PROPOSALS_AFTER_EXECUTION.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
