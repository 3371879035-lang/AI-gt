"""Selective NPY payload decoding and ordered top-level cache binding only.

No paths, file loading, model imports or training here; NumPy is passed by caller.
ZIP seeking may decompress skipped bytes internally. Only requested payload
intervals are numerically decoded; this is not a claim of no physical disk reads.
"""


def selective_targets(np, stream, nrows, allowed, guard=lambda: None):
    allowed = tuple(allowed)
    if (not allowed or len(set(allowed)) != len(allowed)
            or any(type(i) is not int or not 0 <= i < nrows for i in allowed)):
        raise ValueError('Exact unique permitted row ids required')
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError('Only reviewed NPY v1/v2 numeric targets')
    if shape != (nrows, 2) or dtype.hasobject or dtype.kind != 'f' or dtype.itemsize not in (4, 8):
        raise ValueError('Expected floating physical target [nrows,2]')
    offset = stream.tell(); out = np.full((nrows, 2), np.nan); intervals = []
    for ordinal, row in enumerate(sorted(allowed)):
        if ordinal % 32 == 0:guard()
        if fortran:
            for column in range(2):
                start = offset + (column*nrows + row)*dtype.itemsize
                stream.seek(start); raw = stream.read(dtype.itemsize)
                if len(raw) != dtype.itemsize:raise ValueError('Truncated permitted target payload')
                out[row,column] = np.frombuffer(raw, dtype=dtype, count=1)[0]
                intervals.append((start, start+dtype.itemsize, row, column))
        else:
            start = offset + row*2*dtype.itemsize
            stream.seek(start); raw = stream.read(2*dtype.itemsize)
            if len(raw) != 2*dtype.itemsize:raise ValueError('Truncated permitted target payload')
            out[row] = np.frombuffer(raw, dtype=dtype, count=2)
            intervals.append((start, start+2*dtype.itemsize, row, 'both'))
    permitted = np.zeros(nrows,dtype=bool);permitted[list(allowed)] = True
    if not np.isnan(out[~permitted]).all() or not np.isfinite(out[permitted]).all() or (out[permitted] <= 0).any():
        raise ValueError('Selective target boundary / physical target failure')
    guard()
    return out, dict(shape=list(shape),fortran_order=fortran,dtype=dtype.str,payload_offset=offset,
                     decoded_rows=len(allowed),decoded_target_values=2*len(allowed),
                     forbidden_rows_decoded=0,requested_payload_intervals=intervals,
                     skipped_payload_numerically_decoded=False)


def checked_partitions(np, indices, nrows):
    expected=('selection_train_idx','selection_valid_idx','train_idx','valid_idx')
    if set(indices)!=set(expected):raise ValueError('Exact partition keys required')
    for key in expected:
        v=indices[key]
        if v.ndim!=1 or v.dtype.kind not in 'iu' or not len(v) or len(np.unique(v))!=len(v) or (v<0).any() or (v>=nrows).any():
            raise ValueError('Integer unique in-range partition rows required')
    a,b,tr,va=[indices[key].astype(int).tolist() for key in expected]
    if set(a)&set(b) or set(tr)&set(va) or set(a)|set(b)!=set(tr):
        raise ValueError('A/B/TR/VA partition violation')
    return a,b,tr,va


def build_worlds(np, diagnostic, indices, cached, metadata):
    """Arrays align to ordered master indices; fit_trace eval_idx can differ order.

    No use of outer_valid predictions or raw model paths/checkpoints. Root's
    separately bound audit certifies deeper provenance; this checks top scope.
    """
    if metadata.get('full_training_weights_used') is not False:
        raise ValueError('Local parent required')
    recipe=metadata['parent_recipe_hash'];traces=metadata['fit_trace']
    specifications=(('selection_train_oof','selection_train_idx','selection_train_oof',('selection_train_oof/inner0','selection_train_oof/inner1','selection_train_oof/inner2')),
                    ('selection_valid_full_a','selection_valid_idx','selection_valid_pred',('selection_valid',)),
                    ('train_oof','train_idx','train_oof',('outer_train_oof/inner0','outer_train_oof/inner1','outer_train_oof/inner2')))
    worlds=[];private=[]
    for name,idxkey,pkey,stages in specifications:
        ids=indices[idxkey].astype(int).tolist();pred=cached[pkey]
        if pred.shape!=(len(ids),2) or not np.isfinite(pred).all() or (pred<=0).any():
            raise ValueError('Exact finite positive cached parent matrix')
        lookup={row:float(pred[j,1]) for j,row in enumerate(ids)};blocks=[]
        for stage in stages:
            records=[v for v in traces if v['stage']==stage]
            if len(records)!=1:raise ValueError('Unique named top fit_trace record required')
            record=records[0];detail=record['detail'];q=tuple(record['eval_idx']);fit=tuple(record['fit_idx']);cal=tuple(detail['calibration_fit_idx'])
            if detail['parent_recipe_hash']!=recipe or detail.get('full_data_calibration_used') is not False:
                raise ValueError('Parent recipe/current-fit calibration contract')
            if any(type(i) is not int for i in q+fit+cal) or any(i not in lookup for i in q):
                raise ValueError('Ordered top record identity mismatch')
            if fit!=cal:raise ValueError('Ordered calibration parent fit mismatch')
            blocks.append(diagnostic.Block(q,fit,tuple(lookup[i] for i in q),cal))
            private.append(dict(world=name,stage=stage,query_ids=q,fit_ids=fit,calibration_fit_ids=cal,
                                calibrated_identity=detail['identity'],calibrated_prediction_sha256=detail['prediction_sha256']))
        worlds.append(diagnostic.World(name,recipe,tuple(blocks)))
    return worlds, private
