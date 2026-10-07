def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='sequential_attention':
        from sequential_model import create as factory
    elif config['method']=='channel_normalization':
        from channel_model import create as factory
    else:raise ValueError('Frozen grammar method')
    return factory(config)
