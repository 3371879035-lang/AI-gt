from pathlib import Path
import json, hashlib, ast, math, urllib.request
R=Path(r'D:\AI+钢铁2\research\20261003_causal_reset'); O=R/'model_dream/after_latent_pool_feedback'; F=R/'model_dream/frozen_latent_pool_4625761bb856'
source=(F/'source.py').read_text(encoding='utf-8-sig')
source=source.replace('class AggregationOrderNet(nn.Module):','class CrossMomentNet(nn.Module):').replace('pool_before_decode=True','cross_moment_active=False').replace('self.pool_before_decode = bool(pool_before_decode)','self.cross_moment_active = bool(cross_moment_active)\n        self.cross_gate = nn.Parameter(torch.zeros(width))')
a=source.index('        values = self.label('); b=source.index('        return prediction',a)
source=source[:a]+'''        label_values = self.label(fit_label[indices])
        transfer_values = self.transfer(kq[:, None] - km[indices])
        values = label_values + transfer_values
        w = weights[:, :, None]
        u = torch.tanh(label_values)
        v = torch.tanh(transfer_values)
        uc = u - (w * u).sum(1, keepdim=True)
        vc = v - (w * v).sum(1, keepdim=True)
        cross = (w * uc * vc).sum(1)
        # Both arms own the same zero-initialized gate; control has no gate gradient.
        gate = torch.tanh(self.cross_gate) * float(self.cross_moment_active)
        latent = zq + (w * values).sum(1) + gate * cross
        prediction = self.decoder(latent)
        if return_trace:
            return prediction, dict(indices=indices, weights=weights, values=values,
                                    cross_moment=cross, gate=gate, latent=latent)
''' + source[b:]
source=source.replace('Author-TabR-inspired aggregation-order intervention; from scratch, CPU only.','Bounded support label-feature cross-moment graph; SOURCE ONLY.\n\nOwned adaptation, not a reproduction of second-order GNN pooling.\nImport requires caller preimport RAM admission and native thread=1.\nNo training adapter or fit authorization is supplied here.')
ast.parse(source); (O/'source.py').write_text(source,encoding='utf-8')
paths=[F/'source.py',F/'adapter/main.py',F/'protocol.json',R/'reviews/ASTRA_ULTRA_LATENT_POOL_AUDIT.json',R/'reviews/LATENT_POOL_ROOT_ENGINEERING_RESULT_REVIEW.json',R/'model_dream/research_policy_reset_after_complete_failures/HISTORY_BINDINGS.json',R/'model_dream/research_policy_reset_after_complete_failures/MODEL_DECISION.md']
for arm in ['decode_then_pool','pool_then_decode']:
 for name in ['CURVES.json','DIAGNOSTICS.json','FIT_COMPLETE.json','selection_FIXED_PROBE.json','refit_FIXED_PROBE.json','refit_CURVES.json','REPORT.json','COLD_COMPLETE.json']:
  p=F/'adapter/PRIVATE'/arm/name
  if p.exists(): paths.append(p)
old=Path(r'D:\AI+钢铁2\research\20261002_until22\snapshots')
paths += [old/'b8f2f31c6768beed5e66/context_attention.py',old/'14c51113c340155454b4/pair_context.py',R/'model_dream/after_p7_feedback/median_memory.py']
records=[]
for p in paths:
 raw=p.read_bytes(); records.append(dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
 # Text/JSON only, never arrays, serialized models or actual target files.
 if p.suffix=='.json': json.loads(raw.decode('utf-8-sig'))
 else: raw.decode('utf-8-sig')
(O/'HISTORY_BINDINGS.json').write_text(json.dumps(dict(status='READ_ONLY_TEXT_EVIDENCE_BOUND',bindings=records,actual_fit_calls=0,model_loads=0,target_decodes=0),ensure_ascii=False,indent=2),encoding='utf-8')
url='https://raw.githubusercontent.com/divelab/sopool/master/sopool_bimap/graphcnn.py'
try:
 raw=urllib.request.urlopen(url,timeout=20).read(); (O/'AUTHOR_REFERENCE_ONLY.txt').write_bytes(raw)
 ref=dict(url=url,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),executed=False,interpretation='BiMap then embedding transpose-times-embedding; our centered weighted scalar-label/relative-feature cross-moment is an owned narrower adaptation, not author reproduction.')
except Exception as e: ref=dict(url=url,error=str(e),executed=False)
(O/'AUTHOR_PROVENANCE.json').write_text(json.dumps(ref,indent=2),encoding='utf-8')
# Tiny generated algebra only: no numpy/torch import, model instantiation or optimizer.
def cov(w,u,v):
 mu=sum(a*b for a,b in zip(w,u)); mv=sum(a*b for a,b in zip(w,v))
 return sum(a*(b-mu)*(c-mv) for a,b,c in zip(w,u,v))
w=[.5,.5]; u=[-.75,.75]; v=[-.5,.5]
checks={'same_first_moments_different_association':cov(w,u,v)!=cov(w,list(reversed(u)),v),'centered_constant_labels_zero':cov(w,[.4,.4],v)==0,'single_support_zero':cov([1.],[.2],[.8])==0,'joint_support_permutation_invariant':cov(w,u,v)==cov(list(reversed(w)),list(reversed(u)),list(reversed(v))),'zero_gate_exact_origin':0.*cov(w,u,v)==0.,'generated_coordinate_bound':abs(cov(w,u,v))<=1.,'source_ast':True,'no_query_label_argument':'query_label' not in source,'control_gate_mask_explicit':'float(self.cross_moment_active)' in source}
assert all(checks.values())
(O/'GENERATED_ALGEBRA_REPORT.json').write_text(json.dumps(dict(status='PASS_STDLIB_ALGEBRA_AND_AST_ONLY',checks=checks,training_calls=0,torch_imports=0,remaining='Actual tensor gradient/FD and same-init graph tests NOT RUN; no fit_predict/save/load adapter yet'),indent=2),encoding='utf-8')
review=json.loads((R/'reviews/LATENT_POOL_ROOT_ENGINEERING_RESULT_REVIEW.json').read_text(encoding='utf-8-sig'))
(O/'SAME_EPOCH_COMPARISON.json').write_text(json.dumps(review['common_prefix_epoch_comparison'],indent=2),encoding='utf-8')
(O/'MODEL_DECISION.md').write_text('''# Decision: bounded support cross-moment, source-only graph proposal

I select one new representation question: does retaining query-weighted label/relative-feature association before the common nonlinear decoder help transport the parent residual correction? The next graph preserves the existing pooled marginal values and adds a centered cross-moment through a zero-initialized learned gate. This is not a pooling-order/width/temperature/seed/learning-clock rescue. Unknown gain; no new actual fits, runtime imports, target decodes, or model loads.

The completed latent-pool pair used four fits, 78 epochs, 730 updates. Both selected early checkpoints slightly beat the parent on one reused dev0 inner partition. Decode-before-pool selects epoch9 (4.9736157765 min), pool-before-decode epoch5 (4.9755866251), parent4.9899357689. At matched epoch5 the pooled arm is worse by0.00137503 min; at9 worse by0.00919567; differences change sign along the whole common prefix. Fit continues falling while inner rises to5.41847/5.36154. This establishes neither a universal aggregation-order winner nor convergence. The final root review confirms all eight selected/terminal/refit same/fresh cold checks bitwise exact, reorder tolerance passed, and zero-fit serialization recovery preserved the original failure. There is no outer/official gain, candidate, or ZIP.

At fixed parameters and attention the existing pooled graph is D(zq + weighted L(y) + weighted T(relative-key)), with L affine. Thus it retains the weighted mean of labels, plus a separate relative-feature mean. Keeping marginal means fixed can remove information about label-feature association. The proposed branch uses u=tanh(L(y)), v=tanh(T(relative-key)), c=weighted[(u-mean(u))*(v-mean(v))]. It represents one coordinatewise joint statistic, not a full covariance matrix or independent label statistics. Bounded coordinates follow Cauchy-Schwarz and tanh range; this does not bound the full learned served function. Gate initialization zero yields the same initial latent and parent output; at zero decoder head initial upstream/gate gradients are zero, so staged activation must be measured rather than assumed.

Historical restriction: E218/context_attention and pair_context already concatenate relative latent and memory targets through a nonlinear pair function before pooling target outputs. E219/222/226 also have nonlinear joint PC after target pooling. Therefore this is not the first joint label-feature encoding or postpool nonlinearity. The distinction is retaining a centered joint latent statistic alongside original means before the same decoder, with a matched mask control. Median memory changes target distribution summary; it does not supply this latent cross-moment. The old history audit contains broader covered families; no blanket novelty claim is made for second-order methods. Frozen parent-world diagnosis remains a separate unresolved task; this proposal does not claim literal pipeline LOO or untouched development evidence.

The author second-order-pooling source uses BiMap followed by H-transpose H for graph embeddings. That supports the representation principle of second moments; it is not regression evidence and this source does not reproduce the author GNN. No author datasets/dependencies/weights are used. Only public source text is saved and hashed.

Risk: additional association capacity may memorize noisy label patterns sooner and worsen the already-observed late overfit. Selection on reused dev0 cannot certify generalization. Actual gate activity, fixed-parameter label-association probes, matched-epoch trajectories and selected-own-refit behavior discriminate the mechanism; merely better fit does not. A negative finite pilot stops this recipe without seed/clock rescue.

This delivery is a graph and algebra proposal, not training-ready engineering. Full tensor contracts and an independently reviewed worker adapter are required before root can authorize actual fitting. Proposer authorship is distinct from a numerical prediction network dreaming or editing itself.
''',encoding='utf-8')
(O/'PROTOCOL.json').write_text(json.dumps(dict(status='PROPOSED_NOT_AUTHORIZED_NOT_TRAINING_READY',arms=['masked_cross_moment','active_cross_moment'],intervention='zero-gated centered weighted latent label-feature cross moment',common=dict(width=48,neighbors=32,seed=2026100307,max_epochs=180,patience=25,batch_size=128,lr=.001,weight_decay=.001,grad_clip=5.,epoch0_exact_parent=True),finite_budget=dict(fit_calls=4,max_epochs_total=720,max_optimizer_updates=23040,fit_rows_cap=4096),control='same gate parameter created zero; multiplication by fixed0 blocks gradient',capacity_disclosure='treatment can learn48 gate coefficients, control effective capacity excludes them; same stored graph/parameters/init but not same active function class',selection='original worker selection then fresh own refit at own selected clock, no query label use in fit, outer y NaN',labels='current-fit raw Time support only; normalized with current fit; nonself support identity mask; normalization and learned params use whole fit, not literal pipeline LOO',served='parent Iron copied; parent Time plus fit-SD scaled correction floor1e-6',resources=dict(native_threads=1,cpu_cap=20,logical=22,reserve=2,preimport_available_gib=5.9,runtime_available_gib=5.),remaining_gate=['full tensor same-init and original pooled-control equality','support/query key and gate gradient staged activation and finite differences away from topk ties','no dependence on excluded support label at fixed parameters/normalizer','control gate remains zero; active joint association changes at equal marginals','fit-local preprocessing/normalization/refit reconstruction and serialization','original worker selective-label protocol/resource STOP and duplicate launch guards','selected+terminal+own-refit full curves and same/fresh cold','root independent source/helper gate before any actual data/model fit'],official_or_outer_gain=False),indent=2),encoding='utf-8')
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in O.iterdir() if p.is_file() and p.name!='MANIFEST.json'}
(O/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(dict(output=str(O),source_sha256=manifest['source.py'],files=len(manifest),contracts=len(checks),actual_fit_calls=0),indent=2))
