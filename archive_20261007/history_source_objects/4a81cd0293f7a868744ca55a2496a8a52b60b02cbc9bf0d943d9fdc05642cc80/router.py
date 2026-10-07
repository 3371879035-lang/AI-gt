def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='numerical_embedding':
        from embedding_model import create as factory
    elif config['method']=='column_compression':
        from column_model import create as factory
    else:raise ValueError('Frozen finite compressed-column grammar')
    return factory(config)
