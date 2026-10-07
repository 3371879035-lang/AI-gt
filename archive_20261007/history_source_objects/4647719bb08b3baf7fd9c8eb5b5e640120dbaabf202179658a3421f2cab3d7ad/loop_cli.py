"""Pure protocol publication. Does not launch or construct any model."""
import argparse,json
from pathlib import Path
from loop_protocol import read,consume,bootstrap,publish
def main():
    p=argparse.ArgumentParser();p.add_argument('--study',required=True);p.add_argument('--study-sha256',required=True)
    p.add_argument('--output-directory',required=True);p.add_argument('--decision');p.add_argument('--decision-sha256')
    p.add_argument('--observation');p.add_argument('--observation-sha256');p.add_argument('--science-committed',type=int,default=0)
    p.add_argument('--bootstrap',action='store_true');a=p.parse_args()
    study=read({'path':a.study,'sha256':a.study_sha256})
    if a.bootstrap:
        if a.decision or a.observation:raise ValueError('Bootstrap has no observed feedback')
        result=bootstrap(study,a.output_directory)
    else:
        result=consume(study,{'path':a.decision,'sha256':a.decision_sha256},
            {'path':a.observation,'sha256':a.observation_sha256},a.output_directory,a.science_committed)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
