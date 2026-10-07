import os, glob, sys
base = r'C:\Users\huani\.codex\worktrees\duration-ordinal'
print('base exists:', os.path.isdir(base))
for d in sorted(os.listdir(base)):
    print('  child:', ascii(d), os.path.isdir(os.path.join(base,d)))
root = None
for d in os.listdir(base):
    if d.startswith('AI+'):
        root = os.path.join(base,d)
print('root:', ascii(root))
if root:
    print('root exists:', os.path.isdir(root))
    for d in sorted(os.listdir(root)):
        print('   ', ascii(d), 'dir' if os.path.isdir(os.path.join(root,d)) else 'file')
    work = os.path.join(root,'work')
    print('work exists:', os.path.isdir(work))
    if os.path.isdir(work):
        for d in sorted(os.listdir(work))[:80]:
            print('     work/:', ascii(d))
