def create(config):
    if config['line']=='grownet':
        from grownet_model import create as factory
    elif config['line']=='rfm_crossfit':
        from rfm_model import create as factory
    elif config['line']=='decoded_kernel':
        from robust_kernel_model import create as factory
    else:
        raise ValueError('Unknown frozen mechanism')
    return factory(config)
