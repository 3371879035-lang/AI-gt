def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='numerical_embedding':
        from embedding_model import create as factory
    elif config['method']=='learned_retrieval':
        from retrieval_model import create as factory
    else:raise ValueError('Frozen finite retrieval grammar')
    return factory(config)
