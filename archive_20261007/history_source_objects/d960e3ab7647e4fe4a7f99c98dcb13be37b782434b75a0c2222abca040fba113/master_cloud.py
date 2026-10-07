from runner import run
if __name__=='__main__':
    import os
    run(os.environ.get('CAP_PATH','caps/dev0.npz'),os.environ.get('OUT_PATH','runs/cloud_dev0'),int(os.environ.get('SEGMENTS','4')))
