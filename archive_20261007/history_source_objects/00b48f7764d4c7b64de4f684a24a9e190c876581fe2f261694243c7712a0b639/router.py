def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='warm_t2':
        from warm_model import create as factory
    elif config['method']=='factor_adaptation':
        from factor_model import create as factory
    elif config['method']=='kronecker_gradient':
        from gradient_model import create as factory
    else:raise ValueError('Unknown frozen method')
    return factory(config)
