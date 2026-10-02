def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='shared_field_posterior':
        from field_model import create as factory
    elif config['method']=='rank_field_posterior':
        from rank_model import create as factory
    elif config['method']=='latent_quantile_posterior':
        from quantile_model import create as factory
    else:
        raise ValueError('Frozen grammar method')
    return factory(config)
