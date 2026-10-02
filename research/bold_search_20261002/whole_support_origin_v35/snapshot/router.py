def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='numerical_embedding':
        from embedding_model import create as factory
    elif config['method']=='axial_context':
        from axial_model import create as factory
    elif config['method']=='whole_support':
        from whole_model import create as factory
    else:raise ValueError('Frozen full-support grammar')
    return factory(config)
