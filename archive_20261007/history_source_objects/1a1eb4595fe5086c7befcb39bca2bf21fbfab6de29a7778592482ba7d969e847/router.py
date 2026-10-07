def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    else:
        from orthogonal_model import create as factory
    return factory(config)
