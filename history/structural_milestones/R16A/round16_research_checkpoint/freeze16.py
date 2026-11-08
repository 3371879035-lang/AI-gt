from setup16 import *
from datetime import datetime,timezone
import hashlib
conf={
'version':'round16_joint_response_target_specific',
'frozen_utc':datetime.now(timezone.utc).isoformat(),
'baseline':'round15_response_derivative_shared_kernel',
'iron_surface':{'mode':'surface','alpha':100,'signal':'sign','offset':'full','target':'iron','step':-.5},
'iron_transport':{'target':'time','mode':'response','alpha':100,'signal':'mean','order':1,'step':-1.5,'output_column':0},
'iron_lowrank':{'target':'iron','coordinate':'core','penalty':.0003,'signal':'mean','step':-.75},
'time_joint':{'pair_alpha':100,'transport_alpha':100,'signal':'mean','step':-.25,'output_column':1},
'development_seeds':SEEDS,'confirmation_seed':914731,'target':96.45,
'input_protocol':'Inherited public unlabeled X context, including validation and test features; all supervised fits use current training labels. IDs are join/output only.',
'selection_scope':'New families and fixed global steps selected using six repeatedly reused development partitions; not nested independent validation. New seed is same-label partition confirmation, not a new test set.'}
p=ROOT16/'frozen16.json';p.write_text(json.dumps(conf,ensure_ascii=False,indent=2));(ROOT16/'frozen16.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest());print(p.read_text())
