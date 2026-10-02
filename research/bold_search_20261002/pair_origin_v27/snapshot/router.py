def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='warm_t2':
        from warm_model import create as factory
    elif config['method']=='sequential_attention':
        from sequential_model import create as factory
    elif config['method'] in ('pair_warm','pair_direct'):
        from pair_model import create as factory
    else: raise ValueError('Frozen finite pair grammar')
    return factory(config)
