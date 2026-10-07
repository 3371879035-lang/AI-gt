def create(config):
    if config['line']=='field_graph':
        from field_model import create as factory
    elif config['line']=='anova_kernel':
        from anova_model import create as factory
    elif config['line']=='tangent_function':
        from tangent_model import create as factory
    else:
        raise ValueError('Unknown frozen structural line')
    return factory(config)
