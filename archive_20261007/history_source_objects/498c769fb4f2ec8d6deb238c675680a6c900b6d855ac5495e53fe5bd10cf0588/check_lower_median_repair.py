"""Pure CPU order-statistic/RNG proof; no model, backward, optimizer, or CUDA."""
import ast
import difflib
from pathlib import Path
import torch
from source.packet_contract import require,sha,tree_hash,write_new

HERE=Path(__file__).resolve().parent

def main():
    old=HERE/'reviews/model_pre_lower_median_v2.py';new=HERE/'source/model.py'
    before=old.read_text(encoding='utf-8');after=new.read_text(encoding='utf-8')
    a='        base = (fit_y/units).log().median(0).values'
    b="        base = torch.quantile((fit_y/units).log(), .5, dim=0, interpolation='lower')"
    require(before.count(a)==1 and after==before.replace(a,b),'Exactly one reviewed source-line change')
    require(sha(old)=='bc7f10d2d660af0bde388efcb0213bac52a43e2eb7564762a4fedeb080d48e31','Authorized previous model bytes')
    ast.parse(after)
    oldtree=ast.parse(before);newtree=ast.parse(after)
    oldnodes={n.name:ast.dump(n,include_attributes=False) for n in oldtree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    newnodes={n.name:ast.dump(n,include_attributes=False) for n in newtree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    changed=[name for name in oldnodes if oldnodes[name]!=newnodes[name]]
    require(changed==['MiniEnsemble'],'Only MiniEnsemble constructor changed; NCA functions/classes identical')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    rng_before=tree_hash(torch.get_rng_state());rows=[]
    for n in (1,2,3,4,23,24,1467,1468):
        for dtype in (torch.float32,torch.float64):
            for case in ('distinct','ties','all_equal'):
                v=torch.arange(n,dtype=dtype)
                if case=='ties':v=(v//3)-n/6
                elif case=='all_equal':v=torch.full((n,),-1.25,dtype=dtype)
                else:v=torch.sin(v*.13)+v*.03
                values=torch.stack([v.flip(0),v*2.3-.17],1)
                median=values.median(dim=0).values
                quantile=torch.quantile(values,.5,dim=0,interpolation='lower')
                ordered=values.sort(dim=0).values[(n-1)//2]
                require(torch.equal(median,quantile) and torch.equal(quantile,ordered),'Exact lower order statistic')
                rows.append({'rows':n,'dtype':str(dtype),'case':case,'two_target_byteexact':True})
    require(tree_hash(torch.get_rng_state())==rng_before,'Pure calibration operations do not consume RNG')
    diff=''.join(difflib.unified_diff(before.splitlines(keepends=True),after.splitlines(keepends=True),
                                   fromfile='model_pre_lower_median_v2.py',tofile='source/model.py'))
    diff_path=HERE/'LOWER_MEDIAN_REPAIR_v3.patch'
    with diff_path.open('x',encoding='utf-8') as f:f.write(diff)
    write_new(HERE/'LOWER_MEDIAN_REPAIR_CPU_PROOF_v3.json',{'schema':'model_dream_lower_median_math_repair_v1',
        'passed':True,'old_model_sha256':sha(old),'new_model_sha256':sha(new),'patch_sha256':sha(diff_path),
        'only_changed_AST_component':'MiniEnsemble.__init__.base order-statistic operator',
        'NCA_AST_unchanged':True,'even_odd_and_tied_two_target_cases':rows,'cases':len(rows),
        'mathematics':'Both return the sorted value at zero-based floor((n-1)/2); lower interpolation preserves torch.median even-n convention.',
        'torch_CPU_RNG_unchanged':True,'torch_determinism_remains_enabled':True,'models_constructed':0,
        'AdamW_updates':0,'backward_calls':0,'GPU_context_created':False,'query_truth_read':False,
        'CUDA_support_is_not_proven_by_this_CPU_fixture':True})

if __name__=='__main__':main()
