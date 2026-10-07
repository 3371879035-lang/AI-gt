"""Pure decisions for actual receipts; no science IO/numerical imports."""
def pair_initial(settings):
    fields=('stage','epochs','seed','optimizer','sharp_radius','learning_rate','weight_decay','batch_size','gradient_clip','freeze_bodies',
            'initial_state_sha256','initial_anchor_state_sha256','epoch0_query_sha256','order_sha256','parent_recipe_hash','parent_stage_hash','data_hash','stage_boundary','source_sha256','replay_receipt_sha256')
    if len(settings)!=2:raise ValueError('Exactly two stage arms')
    for field in fields:
        if settings[0][field]!=settings[1][field]:raise ValueError('Anchor-only paired intervention drift '+field)
    if settings[0]['epochs']!=20 or settings[0]['seed']!=261002:raise ValueError('Frozen20/E235seed')
    if {s['training_anchor_use_kind'] for s in settings}!={'row_excluded_oof','supervised_self_fit_anchor'} or any(s['serving_reads_training_anchor'] for s in settings):raise ValueError('Explicit train-only anchor split, shared query graph')
    return dict(status='ACTUAL_PAIR_INITIAL_STATE_QUERY_EPOCH0_AND_CLOCK_MATCHED',fields=fields)
def cold_errors(fresh_exact,iron_error,time_error):
    import math
    if fresh_exact is not True or any(not math.isfinite(e) or e<0 for e in (iron_error,time_error)) or iron_error>1e-8 or time_error>1e-4:raise ValueError('Fresh exact; reverse/batch explicit native precision engineering HOLD')
    return dict(fresh_exact=True,order_batch_tolerance_min=1e-4,order_batch_tolerance_ton=1e-8,measured_iron_error_ton=iron_error,measured_time_error_min=time_error)
def teacher_scope(fit,query,parent_fit,predicted,ancestors,use_kind):
    fit,query,parent_fit,predicted,ancestors=map(set,(fit,query,parent_fit,predicted,ancestors))
    if fit&query or not parent_fit<=fit or not ancestors<=parent_fit or ancestors&query:raise ValueError('Teacher ancestry outside current stage FIT')
    if use_kind=='row_excluded_oof':
        if ancestors&predicted or not predicted<=fit:raise ValueError('False OOF exclusion')
    elif use_kind=='supervised_self_fit_anchor':
        if not predicted<=fit:raise ValueError('SelfFIT anchor only FIT predictions')
    else:raise ValueError('Declared teacher role')
    return True
