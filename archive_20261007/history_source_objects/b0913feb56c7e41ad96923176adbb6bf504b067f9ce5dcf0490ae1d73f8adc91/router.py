def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='numerical_embedding':
        from embedding_model import create as factory
    elif config['method']=='arithmetic_attention':
        from arithmetic_model import create as factory
    else:raise ValueError('Frozen arithmetic grammar')
    return factory(config)
