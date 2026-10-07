import pathlib,json,hashlib
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[1];OLD=HERE.parent/'after_cross_target_exchange_feedback'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,v):(HERE/n).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
bindings={}
def read(p):
    s=p.read_text('utf-8-sig');bindings[str(p)]=sha(p);return s
prior=read(OLD/'bayesian_partition.py')
history=json.loads(read(OLD/'HISTORY_BINDINGS.json'))
for p in history['frozen_executed_sources']:read(pathlib.Path(p))
for p in [OLD/'MODEL_DECISION.json',OLD/'PROTOCOL.json',OLD/'actual_engineering/REPORT.json',ROOT/'reviews/BAYESIAN_PARTITION_ROOT_ENGINEERING_RESULT_REVIEW.json',ROOT/'reviews/BAYESIAN_PARTITION_COMPACT_CURVES.json',ROOT/'SUPERVISOR.txt',ROOT/'RESEARCH_PLAN.json',ROOT/'HISTORY_DEFECTS_AND_RESEARCH_RESET.txt']:read(p)
curves={}
for arm in ('frozen_partition','moving_partition'):
    v=json.loads(read(OLD/'actual_engineering'/f'{arm}_CURVES.json'))
    curves[arm]={}
    for phase in ('selection','refit'):
        rows=v[phase]
        assert [r['epoch'] for r in rows]==list(range(len(rows)))
        # Visit every numerical leaf, rather than only final summaries.
        numbers=[value for row in rows for value in row.values() if isinstance(value,(int,float))]
        curves[arm][phase]=dict(rows=len(rows),numeric_fields_read=len(numbers),first=rows[0],last=rows[-1])
write('HISTORY_BINDINGS.json',dict(input_hashes=bindings,all_previous_selection_refit_curves=curves,previous_completed_history=history,actual_model_data_loaded=False))
addition='''
def change_nodes(tree):
    # A cherry has two terminal children. Its own rows and rule domain do not
    # change when its rule changes, nor does the eligible-cherry set.
    return [v for v in prune_nodes(tree) if len(v['rules'])>1]

def change_proposal(tree,index,alternative_index,z,grid,c):
    out=clone(tree);eligible=change_nodes(out);v=eligible[index]
    alternatives=[r for r in v['rules'] if r!=v['rule']]
    rule=alternatives[alternative_index];j,t=rule;rows=v['rows'];mask=z[rows,j]<=t
    qf=-math.log(len(eligible))-math.log(len(alternatives))
    v['rule']=rule;v['left']=node(rows[mask],v['depth']+1,z,grid,c)
    v['right']=node(rows[~mask],v['depth']+1,z,grid,c)
    qr=-math.log(len(change_nodes(out)))-math.log(len(v['rules'])-1)
    return out,qf,qr

def change_step(tree,residual,sigma2,tau2,z,grid,c,rng,active):
    pool=change_nodes(tree)
    if not pool:return tree,dict(proposed=0,accepted=0,log_accept=None)
    index=int(rng.integers(len(pool)));ri=int(rng.integers(len(pool[index]['rules'])-1))
    out,qf,qr=change_proposal(tree,index,ri,z,grid,c)
    a=log_accept(tree,out,qf,qr,residual,sigma2,tau2)
    accepted=math.log(max(float(rng.random()),1e-300))<min(0.,a)
    return (out if accepted and active else tree),dict(proposed=1,accepted=int(accepted and active),log_accept=float(a))

'''
s=prior.replace("arm='moving_partition'","arm='migrate_cherry'")
s=s.replace("('moving_partition','frozen_partition')","('migrate_cherry','veto_cherry')")
s=s.replace('def mixture_median(',addition+'def mixture_median(')
s=s.replace("noise_rng=np.random.default_rng(seed+2)","noise_rng=np.random.default_rng(seed+2);change_rng=np.random.default_rng(seed+3)")
s=s.replace("accepted=0;after=0","accepted=0;after=0;change_total=0")
s=s.replace('proposed=0;newaccepted=0','proposed=0;newaccepted=0;change_proposed=0;change_accepted=0')
s=s.replace("active=epoch<=c['burn_in'] or c['arm']=='moving_partition'","active=True # Both arms retain original grow/prune motion at every sweep.")
s=s.replace("for leaf in leaves(t):", "if epoch>c['burn_in']:\n                    t,ci=change_step(t,residual,sigma2,tau2,z,grid,c,change_rng,c['arm']=='migrate_cherry')\n                    change_proposed+=ci['proposed'];change_accepted+=ci['accepted']\n                for leaf in leaves(t):")
s=s.replace('accepted+=newaccepted','accepted+=newaccepted;change_total+=change_accepted')
s=s.replace('row=dict(epoch=epoch,','row=dict(epoch=epoch,cherry_proposals=change_proposed,cherry_accepted=change_accepted,cherry_accepted_total=change_total,')
s=s.replace("if c['arm']=='frozen_partition' and budget>=c['burn_in'] and burn_hash!=terminal_hash:raise AssertionError('Frozen topology changed')","if c['arm']=='veto_cherry' and change_total:raise AssertionError('Veto changed cherry')")
s=s.replace('diagnostics=dict(fit_rows=',"diagnostics=dict(cherry_accepted_total=change_total,cherry_kernel='uniform eligible cherry and alternative rule; collapsed reversible MH; no delete-regrow intermediate',fit_rows=")
s=s.replace('Control freezes tree topology after identical40-sweep burn-in; leaf/noise','Cherry migration treatment versus evaluate-and-veto control after identical40 sweeps.\nBoth retain original grow/prune moves; leaf/noise')
(HERE/'posterior_migration.py').write_text(s,encoding='utf-8')
helper=read(OLD/'actual_engineering/run.py')
helper=helper.replace('bayesian_partition.py','posterior_migration.py').replace('frozen_partition','veto_cherry').replace('moving_partition','migrate_cherry').replace('BAYESIAN_PARTITION_SOURCE_ROOT_REVIEW','POSTERIOR_MIGRATION_SOURCE_ROOT_REVIEW').replace('2ec5eec2cde0554f9c1407229165ff72fdf0727544e539d8a0da237fd6c148f7',sha(HERE/'posterior_migration.py'))
(HERE/'actual_engineering').mkdir(exist_ok=True)
(HERE/'actual_engineering/run.py').write_text(helper,encoding='utf-8')
protocol=json.loads((OLD/'PROTOCOL.json').read_text('utf-8'));protocol.update(module='posterior_migration.py',arms=['veto_cherry','migrate_cherry'],root_gate='reviews/POSTERIOR_MIGRATION_SOURCE_ROOT_REVIEW.json',state='SOURCE_ONLY_NO_ACTUAL_EXECUTION',control='both original moving topology; cherry evaluation identical extra operation but control vetoes; common first40 exact',max_cherry_attempts_per_tree_per_sweep=1,clock_extension=False,compute_limit='same sweep cap and equal scheduled kernels in arms; extra proposal work vs previous recipe, NOT same wall-clock')
write('PROTOCOL.json',protocol)
write('MODEL_DECISION.json',dict(state='SOURCE_ONLY_PENDING_ROOT_GATE',decision='SUBSTANTIVE_SAME_FAMILY_KERNEL_DEEPENING_NOT_NEW_FAMILY',question='Can a posterior-preserving split relocation escape delete/regrow barriers within the existing160-sweep clock?',evidence='545 actual sweeps; moving27.207t vs frozen29.890t but W0720.112t; exact prefix40; matched-clock benefit; still improving at160, no convergence',qualification='Old sampler cannot replace an occupied cherry split without a deletion followed by regrowth. A reversible direct rule migration adds adjacency to posterior state graph, without changing likelihood/prior/representation or clocks. This tests a specific inference limitation rather than claiming weak models become candidates.',primary_source='https://raw.githubusercontent.com/balajiln/pgbart/master/src/treemcmc.py',author_source_read='STEP_NAMES grow/prune/change/swap; restricted cherry-only original implementation here, not author full change/swap reproduction',history='Hard-affine/ordered trend/Laplace boost/honest leaves/CDF sources read and hashbound; prior completed history preserved. No novelty for Bayesian tree family, median readout, Gaussian likelihood or robust loss.',mechanism_control='Same grow/prune+Gaussian/noise Gibbs. After40 add one collapsed cherry-change MH; control evaluates exact same proposal machinery with veto. Separate RNG avoids perturbing old sampler control.',unknown=['No actual effect measured','Migration restricted to terminal-child splits; may not overcome deeper barriers','Empirical Bayes Gaussian/L1 mismatch remains','Inference improvements may be too small to bridge strong-parent gap','Development reused; no untouched evaluation','Extra compute relative to old recipe, although treatment/control both pay proposal work'],policy='No official diagnostic submission ticket justified now; no candidate ZIP; E215 recommendation stays withdrawn;96.5136 archive only',actual_training_executed=False,official_data_or_weights_loaded=False))
print(json.dumps(dict(source_sha256=sha(HERE/'posterior_migration.py'),helper_sha256=sha(HERE/'actual_engineering/run.py'))))
