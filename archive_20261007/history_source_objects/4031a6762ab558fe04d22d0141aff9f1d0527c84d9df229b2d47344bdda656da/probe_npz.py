import zipfile, glob, os
for p in sorted(glob.glob(r'D:\AI+钢铁\archive\research_packages_20260927\*.zip')):
    z=zipfile.ZipFile(p); ns=z.namelist()
    npz=[n for n in ns if n.endswith('.npz')]
    base=[n for n in npz if 'baseline' in n or 'dev0' in n or 'dev1' in n or 'dev2' in n]
    proto=[n for n in ns if n.endswith('PROTOCOL.json') and ('overnight' in n or 'massdream' in n)]
    print(os.path.basename(p))
    print('   npz total=%d  fold-npz=%d' % (len(npz), len(base)))
    for n in base[:8]: print('      ', n)
    for n in proto[:5]: print('      PROTO:', n)
    z.close()
