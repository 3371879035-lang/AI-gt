# Independent arithmetic feature attention V33

Primary author sources: https://github.com/aigc-apps/AMFormer
https://arxiv.org/html/2402.02334v1 Sections4.1eq2-4 and4.2.
https://raw.githubusercontent.com/aigc-apps/AMFormer/main/models/AM_Former.py
https://raw.githubusercontent.com/aigc-apps/AMFormer/main/models/Attention/blocks.py
This is an independent fixed small regression adaptation, not authors' complete
code or a replication of their benchmark performance. No outside weights/data.

21 numerical FIT-standardized fields have distinct affine32D embeddings; one
category token has FITonehot+unknown. Two arithmetic blocks each have two full
allocated streams. Same-allocation two-additive vs additive+product isolates
arithmetic, data-dependent vs learned22prompt queries isolates query source.
Each stream32D,4heads,perquery top3 logits masked then softmax. Product branch
uses log(1+ReLU(normalized embeddings)), learned q/k/v and exp of aggregated
projected logvalues clipped to[-12,12]. This is explicitly the author's +1
variant, not silently paper epsilon. Linear projection can make exponents signed;
it is not a bare product of untransformed physical raw fields. Saturation is
reported. Author's grouped gather convolution is replaced by paper-style masked
weighted aggregation, and author GLOBAL batch min/max before exp is not adopted.
Bound is fixed per element, no dependence on other inference query rows.

Vertical candidate concat22+22 followed by learned44->22 token-dimension fusion,
residual and pre-normalized64D FFN/GELU. Final tokenmean and32->64->1/2 head,
lastlinear zero ensures all paired initial functions equal and Time exactT2.
Same tensors are allocated for every mode; disabled modules not active capacity.
Optional numeric-only32->1 decoder,2 PC gradientsteps .2/(1+Frobenius²). All
modes share .01 reconstruction objective, categories not reconstruction targets.
No FIT-memory retrieval, crossquery attention or synthetic foundation prior.

120 fullFIT updates, AdamW.001/decay.0001/clip2 fixed. MAE in original target units
normalized by FIT means, raw22 directdual never reads both NaNparent slots.
Time uses lawful ownFIT row-excluded OOF only as outputoffset and target residual;
oldIronexact. Official FIT-only stats/categories/initialization, actual FIT/query
IDs disjoint. owninner selects completed0/20/40/80/120 then freezes graph/epoch
before label-blind outer. Test/outertruth physically absent from worker/model.

Five mechanisms per origin: data_additive,data_product,prompt_additive,
prompt_product,prompt_product_pc. Initial data/add/product and promptadd are
protected; ownfold real Bayesian feedback orders four unseen promptproduct/PC
arms in four finite waves, not a fixed parameter/seed grid. Exact actual oldV28
neural/T2/forest controls and blind outputhash gate before metrictruth.
Finite grammar/reused devfolds/related replay worlds/noise floor uncalibrated;
same replay terminals never advertised as improved search policy. No full
DreamRSI/RRSI arbitrary-source self-research or96.53 result claimed.
V32 fullrefit completed but independent trajectory audit remains in progress,
so new source is not an audit-certified replacement or a submission candidate.
