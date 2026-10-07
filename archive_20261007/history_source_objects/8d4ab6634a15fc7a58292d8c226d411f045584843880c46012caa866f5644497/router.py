def create(config):
    line=config['line']
    if line=='t2_conditional':
        from conditioned_model import create as factory
    elif line=='t2_l1':
        from loss_model import create as factory
    elif line=='t2_honest':
        from honest_model import create as factory
    else:raise ValueError('Unknown structural line')
    return factory(config)
