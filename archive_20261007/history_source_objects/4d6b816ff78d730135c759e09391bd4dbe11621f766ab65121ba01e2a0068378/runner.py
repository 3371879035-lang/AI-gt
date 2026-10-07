import argparse,json
from controller import run,snapshot
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['daemon','snapshot']);action=parser.parse_args().action
    if action=='snapshot':print(json.dumps(snapshot(),ensure_ascii=False))
    else:run()
