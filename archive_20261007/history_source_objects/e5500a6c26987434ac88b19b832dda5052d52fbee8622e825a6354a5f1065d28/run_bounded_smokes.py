import pathlib,subprocess
O=pathlib.Path(__file__).resolve().parent
for fold,arm in [('dev0','frozen'),('dev0','in_fit'),('dev1','frozen'),('dev1','in_fit'),('dev1','oof')]:subprocess.run([r'D:\python\python.exe','-X','utf8','-B',str(O/'worker_template.py'),'--job',str(O/'jobs'/('smoke_'+fold+'_'+arm+'.json'))],check=True)
