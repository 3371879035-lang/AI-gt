import numpy as np
import torch

def tiny_checkpoint(seed=17):
    g=torch.Generator().manual_seed(seed);c,w=4,3
    random=lambda *shape:torch.randn(*shape,generator=g)*.08
    return dict(recipe=dict(backbone='additive',interaction_kind='product_augmented',mode='median_mae',width=w,depth=2,
         input_features=['air_volume','cold_air_press','hot_air_press'],pair_names=[['air_volume','cold_air_press']]),
         cols=[1],center=[0.,0.,0.],scale=[1.,1.,1.],state_dict={
           'log_center':torch.tensor([np.log(120)],dtype=torch.float32),
           'backbone.input_weight':random(c,w),'backbone.input_bias':random(c,w),
           'backbone.coordinate_weight':random(1,2,w),
           'backbone.pair_weight':random(1,2,w),'backbone.pair_bias':random(1,w),
           'backbone.weights.0':random(c,w,w),'backbone.biases.0':random(c,w),
           'median_head.weight':random(c,w,1),'median_head.bias':random(1)})

