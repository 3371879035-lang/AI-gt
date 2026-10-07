import importlib.util, pathlib, json, numpy as np
p=pathlib.Path(r"D:\AI+钢铁\research\overnight_20260929\distribution_residual_gate.py")
s=importlib.util.spec_from_file_location('d',p); d=importlib.util.module_from_spec(s); s.loader.exec_module(d)
n=10; rng=np.random.default_rng(4); x=rng.normal(size=(48,n)); xe=rng.normal(size=(7,n)); y=np.exp(rng.normal(size=(48,2)))
recipe={"family":"distribution_neural","mode":"median_mae","target_scope":"time","width":12,"depth":2,"epochs":20,"min_epochs":5,"patience":5,"eval_every":5,"inner_fraction":.2,"learning_rate":.001,"weight_decay":.01,"batch_size":16,"aux_weight":.2,"quantiles":[.1,.5,.9],"backbone":"additive","input_features":[f"f{i}" for i in range(n)],"pair_names":[["f0","f1"],["f2","f3"]],"interaction_kind":"residual_gate"}
pred,meta=d.fit_predict(recipe,x,y,xe,seed=260953,feature_names=recipe['input_features'])
print(pred.shape, np.isfinite(pred).all(), (pred>0).all(), meta['selected_epochs'], meta['trainable_parameters'])
