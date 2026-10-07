def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='warm_t2':
        from warm_model import create as factory
    elif config['method']=='risk_t2':
        from risk_model import create as factory
    elif config['method']=='adaptive_t2':
        from adaptive_model import create as factory
    else:
        raise ValueError('Unknown frozen method')
    return factory(config)
