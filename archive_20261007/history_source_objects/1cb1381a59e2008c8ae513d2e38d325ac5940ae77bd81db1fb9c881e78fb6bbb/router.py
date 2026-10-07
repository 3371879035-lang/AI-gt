def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='whole_support':
        from whole_model import create as factory
    elif config['method']=='role_adaptation':
        from role_model import create as factory
    else:raise ValueError('Frozen disjoint-role grammar')
    return factory(config)
