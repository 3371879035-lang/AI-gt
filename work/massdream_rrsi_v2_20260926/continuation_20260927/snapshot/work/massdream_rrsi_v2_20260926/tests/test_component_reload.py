import subprocess,sys,json
from pathlib import Path


def test_component_teacher_loads_in_fresh_process_with_verified_class_registration(tmp_path):
    from run import CHAMPION,HERE,read_train,ALL_FEATURES,TARGETS
    from teacher_calibration import HistoricalComponentTeacher
    import joblib,numpy as np,hashlib
    d=read_train(CHAMPION/'data');x=d[ALL_FEATURES].to_numpy(float);y=d[TARGETS].to_numpy(float)
    m=HistoricalComponentTeacher(ALL_FEATURES).fit(x[:60],y[:60])
    file=tmp_path/'teacher.joblib';joblib.dump(m,file)
    np.savez(tmp_path/'input.npz',x=x[60:63]);expected=m.predict(x[60:63])
    hash=hashlib.sha256(file.read_bytes()).hexdigest()
    code="""import sys,numpy as np
from evaluation.trusted_component_loader import load_component_teacher
m=load_component_teacher(sys.argv[1],sys.argv[2])
np.save(sys.argv[4],m.predict(np.load(sys.argv[3])['x']))
"""
    r=subprocess.run([sys.executable,'-c',code,str(file),hash,str(tmp_path/'input.npz'),str(tmp_path/'pred.npy')],cwd=HERE,capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    np.testing.assert_allclose(np.load(tmp_path/'pred.npy'),expected,rtol=0,atol=1e-8)


def test_loader_checks_hash_before_unpickling(tmp_path):
    from evaluation.trusted_component_loader import load_component_teacher
    import pytest
    p=tmp_path/'not_a_model';p.write_bytes(b'untrusted not a pickle')
    with pytest.raises(ValueError,match='hash'):
        load_component_teacher(p,'0'*64)
