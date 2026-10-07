import zipfile, os, glob
for p in [r'D:\AI+钢铁\archive\research_packages_20260927\高炉结构研究_Attention融合第四轮_20260927.zip',
          r'D:\AI+钢铁\archive\research_packages_20260927\高炉结构研究_交互机制第三轮_20260927.zip',
          r'D:\AI+钢铁\archive\research_packages_20260927\高炉结构研究_第二轮_20260927.zip']:
    z=zipfile.ZipFile(p); ns=z.namelist()
    tops=sorted({n.split('/')[0] for n in ns})
    print(os.path.basename(p), '->', tops[:10])
    print('   sample:', ns[:3])
    z.close()
print()
g=r'D:\AI+钢铁\work\gpt_repo\work'
print('gpt_repo/work exists:', os.path.isdir(g))
if os.path.isdir(g):
    for d in sorted(os.listdir(g)):
        runs=os.path.join(g,d,'runs')
        n = 0
        if os.path.isdir(runs):
            for root,dirs,files in os.walk(runs):
                n += sum(1 for f in files if f=='result.json')
        print('   %-50s result.json=%d' % (d, n))
