from controller import run,snapshot
import argparse,json
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['daemon','snapshot'])
    if p.parse_args().action=='daemon':run()
    else:print(json.dumps(snapshot(),ensure_ascii=False,indent=2))
