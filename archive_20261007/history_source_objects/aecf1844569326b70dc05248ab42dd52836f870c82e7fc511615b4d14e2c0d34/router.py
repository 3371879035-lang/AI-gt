def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='encoder_meta':
        from meta_model import create as factory
    elif config['method']=='robust_conditional':
        from robust_model import create as factory
    else:raise ValueError('Frozen robust-estimator grammar')
    return factory(config)
