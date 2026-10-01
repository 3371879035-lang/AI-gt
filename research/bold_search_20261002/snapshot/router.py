"""Dispatch independent from-scratch research mechanisms."""
def create(cfg):
    if cfg['line'] == 'tabm':
        from tabm_model import create as build
    elif cfg['line'] == 'rfm':
        from rfm_model import create as build
    elif cfg['line'] == 'robust_kernel':
        from robust_kernel_model import create as build
    else:
        raise ValueError('Unknown mechanism')
    return build(cfg)
