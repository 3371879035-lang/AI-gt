def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='posterior_additive_trees':
        from posterior_model import create as factory
    elif config['method']=='soft_posterior_trees':
        from soft_model import create as factory
    else:
        raise ValueError('Frozen grammar method')
    return factory(config)
