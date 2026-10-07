"""Generated metadata and AST contracts only: zero numeric imports/fit/model IO."""
import ast,copy,sys,unittest
import common as c
sys.dont_write_bytecode=True
def stage(which='selected'):
    fit=list(range(1100 if which=='selected' else 1376));q=list(range(len(fit),1376 if which=='selected' else 2065))
    return dict(fold='dev0',stage=which,fit_ids=fit,query_ids=q,normalizer_fit_ids=fit[:],worker_target_ids=fit[:],
                fields=sorted(c.CAPSULE_KEYS),fit_hash=c.rows_hash(fit),query_hash=c.rows_hash(q),
                trained_targets=['Time'],units={'Iron':'ton','Time':'minute'},teacher_nodes={},teacher_uses=[])
def tree(name):return ast.parse((c.H/name).read_text('utf-8-sig'))
class Contracts(unittest.TestCase):
    def test_selected_and_refit_current_fit(self):
        for label in c.STAGES:self.assertEqual(c.stage_contract(stage(label))['status'],'METADATA_BOUNDARY_PASS')
    def test_query_label_ids_absent(self):
        v=stage();v['worker_target_ids']+=v['query_ids']
        with self.assertRaises(ValueError):c.stage_contract(v)
    def test_query_field_absent(self):
        v=stage();v['fields'].append('query_y')
        with self.assertRaises(ValueError):c.stage_contract(v)
    def test_fit_query_overlap_rejected(self):
        v=stage();v['query_ids'][0]=0
        with self.assertRaises(ValueError):c.stage_contract(v)
    def test_no_query_normalizer(self):
        v=stage();v['normalizer_fit_ids']+=v['query_ids']
        with self.assertRaises(ValueError):c.stage_contract(v)
    def test_duplicate_fit_rejected(self):
        v=stage();v['fit_ids'][1]=0
        with self.assertRaises(ValueError):c.stage_contract(v)
    def test_stage_size_rejected(self):
        v=stage();v['fit_ids']=v['fit_ids'][:-1];v['normalizer_fit_ids']=v['worker_target_ids']=v['fit_ids'];v['fit_hash']=c.rows_hash(v['fit_ids'])
        with self.assertRaises(ValueError):c.stage_contract(v)
    def test_row_hash_drift_rejected(self):
        v=stage();v['query_hash']='0'*64
        with self.assertRaises(ValueError):c.stage_contract(v)
    def test_no_silent_dev1(self):
        v=stage();v['fold']='dev1'
        with self.assertRaises(ValueError):c.stage_contract(v)
    def test_native_units(self):
        v=stage();v['units']['Time']='logminute'
        with self.assertRaises(ValueError):c.stage_contract(v)
    def test_no_indirect_teacher_query_truth(self):
        v=stage();v['teacher_nodes']={'bad':{'fit_label_ids':[1100]}}
        with self.assertRaises(ValueError):c.stage_contract(v)
    def test_write_paths_confined(self):
        self.assertEqual(c.own(c.H/'PRIVATE/a').parent,c.H/'PRIVATE')
        for path in (c.INPUT/'BAD.json',c.H/'../../../BAD.json'):
            with self.assertRaises(ValueError):c.own(path)
    def test_science_exact_original(self):
        self.assertEqual(c.sha(c.H/'science.py'),c.SCI_HASH)
        self.assertEqual(c.sha(c.H/'PROVENANCE/original_actual_source/science.py'),c.SCI_HASH)
    def test_fit_keyword_interface_only_fit(self):
        calls=[n for n in ast.walk(tree('fit_worker.py')) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='fit']
        self.assertEqual(len(calls),1);self.assertEqual({k.arg for k in calls[0].keywords},{'fit_x','fit_time','names','fit_ids','arm'})
    def test_worker_no_decoder_or_official_reader(self):
        for name in ('fit_worker.py','cold_worker.py'):
            t=tree(name);imports=[n for n in ast.walk(t) if isinstance(n,(ast.Import,ast.ImportFrom))]
            imported=' '.join(ast.unparse(n) for n in imports)
            self.assertNotIn('packet_prepare',imported);self.assertNotIn('scorer',imported)
            self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr=='INPUT' for n in ast.walk(t)))
            self.assertFalse(any(isinstance(n,ast.Name) and n.id=='decoder' for n in ast.walk(t)))
            for n in ast.walk(t):
                if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='gate':
                    self.assertFalse(any(k.arg=='verify_inputs' and isinstance(k.value,ast.Constant) and k.value.value for k in n.keywords))
    def test_no_training_query_overlap_override(self):
        for name in ('fit_worker.py','cold_worker.py'):
            self.assertFalse(any(isinstance(n,ast.keyword) and n.arg=='allow_training_self_eval' for n in ast.walk(tree(name))))
    def test_persist_model_before_prediction_and_receipt(self):
        text=(c.H/'fit_worker.py').read_text('utf-8')
        self.assertLess(text.index("d/'MODEL.json'"),text.index('model.predict('))
        self.assertLess(text.index("d/'EXPECTED.npy'"),text.index("d/'PERSISTED.json'"))
        self.assertLess(text.index("d/'CURVES.json'"),text.index("d/'PERSISTED.json'"))
    def test_scorer_not_model_loader(self):
        t=tree('scorer.py')
        self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr in ('restore','fit','backend') for n in ast.walk(t)))
        text=(c.H/'scorer.py').read_text('utf-8');self.assertLess(text.index("pair=c.read(c.H/'PAIR_COMPLETE.json')"),text.index('raw=decoder('))
    def test_cold_resume_cannot_fit(self):
        f=next(n for n in tree('run.py').body if isinstance(n,ast.FunctionDef) and n.name=='finish_cold')
        self.assertNotIn('fit_worker.py',ast.unparse(f))
        self.assertIn('previous_attempt_proofs',(c.H/'runtime_primitives/cold_attempts.py').read_text('utf-8'))
    def test_same_pid_changed_command_still_live(self):
        m=c.load(c.H/'runtime_primitives/cold_attempts.py','_contract_cold');old=dict(pid=12,create_time=4,executable='py',cmdline=['old'])
        current=dict(old,cmdline=['changed'])
        self.assertFalse(m.inspect_identity(old,lambda pid:current)['exited'])
    def test_reused_pid_old_identity_exit(self):
        m=c.load(c.H/'runtime_primitives/cold_attempts.py','_contract_cold');old=dict(pid=12,create_time=4,executable='py',cmdline=['old'])
        self.assertTrue(m.inspect_identity(old,lambda pid:dict(old,create_time=5))['exited'])
    def test_cpu_ram_admission_reject(self):
        m=c.load(c.H/'runtime_primitives/resource_guard.py','_contract_guard')
        for free,busy in ((5.8,0),(8.,20.)):
            g=m.PeriodicGuard(lambda:free,lambda:busy,22)
            with self.assertRaises(m.ResourceDeferred):g.admission()
    def test_configured_full_cpu_cap_preserves_ram_floor(self):
        m=c.load(c.H/'runtime_primitives/resource_guard.py','_configured_guard')
        g=m.PeriodicGuard(lambda:6.,lambda:21.,22,cpu_cap=22,minimum_gib=5.9,reserve_gib=5)
        g.admission();self.assertEqual(g.cap,22)
        g=m.PeriodicGuard(lambda:4.9,lambda:0.,22,cpu_cap=22,reserve_gib=5)
        with self.assertRaises(m.RuntimeResourceViolation):g.check()
    def test_matched_parent_keys_not_optional(self):
        k=c.kernel();one={x:'same' for x in k.MATCHED_KEYS};one.update(units={'Iron':'ton','Time':'minute'},metric='MAE')
        k.matched_comparison(one,one)
        for field in ('fit_hash','query_hash','parent_recipe_hash','parent_stage_hash'):
            two=copy.deepcopy(one);two[field]='drift'
            with self.assertRaises(ValueError):k.matched_comparison(one,two)
    def test_source_only_not_reward(self):
        self.assertEqual(c.kernel().classify_result(dict(actual_fit_calls=0)),'NOT_RUN_RESOURCE_OR_SOURCE_ONLY')
    def test_contract_runtime_no_numerical_imports(self):
        self.assertFalse(any(name.split('.')[0] in {'numpy','scipy','torch','science'} for name in sys.modules))
    def test_reservation_exact_and_drift_rejected(self):
        me=dict(pid=31,create_time=5.,executable='python',cmdline=['python','worker','nonce'])
        path=c.H/'PRIVATE/START.json';entry=dict(state='LAUNCHED',token='nonce',identity=me,cmdline=me['cmdline'],budget_gib=1.4,
                   native_threads=1,helper_sha256='a'*64,source_sha256=c.SCI_HASH,start_path=str(path))
        self.assertTrue(c.reservation_contract(entry,me,'nonce','a'*64,path))
        for key,value in (('token','wrong'),('budget_gib',1.3),('native_threads',2),('helper_sha256','b'*64),('source_sha256','c'*64),('start_path','foreign'),('state','RESERVED')):
            other=dict(entry);other[key]=value
            with self.assertRaises(ValueError):c.reservation_contract(other,me,'nonce','a'*64,path)
        for key,value in (('pid',32),('create_time',6.),('executable','other'),('cmdline',['changed'])):
            other=copy.deepcopy(entry);other['identity'][key]=value
            with self.assertRaises(ValueError):c.reservation_contract(other,me,'nonce','a'*64,path)
    def test_reservation_precedes_numeric_work(self):
        for name in ('fit_worker.py','cold_worker.py'):
            text=(c.H/name).read_text('utf-8');self.assertLess(text.index('c.verify_reservation('),text.index('science.backend()'))
if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Contracts);result=unittest.TextTestRunner(verbosity=2).run(suite)
    c.write(c.H/'CONTRACT_REPORT.json',dict(status='STDLIB_CONTRACT_PASS' if result.wasSuccessful() else 'STDLIB_CONTRACT_FAILED',
            tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),official_array_decodes=0,actual_fit_calls=0,
            model_loads=0,numeric_imports=0,scope='GENERATED_METADATA_AST_RESOURCE_EDGE_CONTRACTS_ONLY'))
    sys.exit(0 if result.wasSuccessful() else 1)
