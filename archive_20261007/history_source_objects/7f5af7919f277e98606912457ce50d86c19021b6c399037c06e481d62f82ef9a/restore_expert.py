"""Restore one expert from original recorded epoch; do not select on test data."""
from pathlib import Path
import argparse,json,time
import numpy as np,torch
from runtime import ROOT,FEATURES,load_sources,read_frame

def main():
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);a.add_argument('--data',type=Path,required=True);a.add_argument('--upstream-product',action='store_true');a.add_argument('--model-dir',type=Path,default=ROOT/'models');args=a.parse_args()
    _,_,dist=load_sources();recipe=json.loads((ROOT/'source/product/recipe.json').read_text('utf-8'));p=dist.validate_recipe(recipe)
    epochs=json.loads((ROOT/'source/expert_training_decisions.json').read_text('utf-8'))['epochs'][str(args.seed)]
    if args.upstream_product:
        if args.seed!=260927:raise ValueError('Only the documented upstream seed260927 branch is permitted')
        epochs=json.loads((ROOT/'source/baseline_lineage.json').read_text('utf-8'))['upstream_260927_epochs']
    train=read_frame(args.data,'train');x=train[p['input_features']].to_numpy(float);y=train[['tap_iron','tap_time_len']].to_numpy(float)
    started=time.perf_counter();infer,meta=dist._stage(x,y,[1],p,args.seed,epochs=epochs)
    closure=dict(zip(infer.__code__.co_freevars,[c.cell_contents for c in infer.__closure__]));model=closure['model']
    output=args.model_dir;output.mkdir(parents=True,exist_ok=True);name=('upstream_' if args.upstream_product else '')+f'expert_{args.seed}';target=output/(name+'.pt')
    torch.save({'state_dict':model.state_dict(),'recipe':p,'seed':args.seed,'cols':[1],'center':x.mean(0).tolist(),'scale':np.where(x.std(0)>1e-8,x.std(0),1.).tolist(),'selected_epochs':epochs},target)
    meta.update(seed=args.seed,restored_original_epoch=epochs,epoch_selection='Preserved original training selection metadata; no new selection',test_data_read=False,runtime_seconds=time.perf_counter()-started)
    (output/(name+'.json')).write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'seed':args.seed,'epochs':epochs,'seconds':meta['runtime_seconds'],'model_saved':str(target)}),flush=True)

if __name__=='__main__':main()
