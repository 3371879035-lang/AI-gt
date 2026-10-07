"""Synthetic architecture-only dynamic-class reconstruction fixture."""
import torch

def validate_recipe(recipe):
    if recipe != {'input_features':['left','right']}:
        raise ValueError('synthetic explicit recipe')
    return dict(recipe)

def _model(x_width,y,cols,p,seed):
    if x_width!=2 or list(cols)!=[1]:raise ValueError('synthetic architecture')
    torch.manual_seed(seed)
    class DynamicTiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone=torch.nn.Linear(2,2)
            self.median_head=torch.nn.Linear(2,1)
            self.register_buffer('log_center',torch.tensor([1.],dtype=torch.float32))
        def forward(self,x):
            return torch.exp(self.log_center+self.median_head(torch.tanh(self.backbone(x))))
    return DynamicTiny()
