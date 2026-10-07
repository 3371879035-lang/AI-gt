"""This file is copied into the independently frozen gauge cache."""
import torch

def centered_profile(x,channels,nmain,pairs):
    raw=channels(x);zero=channels(torch.zeros_like(x));out=raw-zero
    for j,(a,b) in enumerate(pairs):
        a0=x.clone();a0[:,b]=0
        b0=x.clone();b0[:,a]=0
        index=nmain+j
        out[:,index]=raw[:,index]-channels(a0)[:,index]-channels(b0)[:,index]+zero[:,index]
    return out
