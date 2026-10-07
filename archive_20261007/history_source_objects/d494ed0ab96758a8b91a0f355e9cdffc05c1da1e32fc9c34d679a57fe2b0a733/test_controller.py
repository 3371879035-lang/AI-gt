from research_policy import rank_jobs,summarize,replay
from controller import capacity,identity,owned_alive
import os,psutil

def main():
    assert capacity(5.6,12,22,0,0,.9)==0
    assert capacity(9,21,22,0,0,.9)==0
    assert capacity(10,10,22,1,1,1)==4
    jobs=[dict(job_id='a',family='A',recipe_hash='bad',stage='structural_child',order=0),
        dict(job_id='b',family='B',recipe_hash='new',stage='pilot',order=1),
        dict(job_id='c',family='C',recipe_hash='confirm',stage='confirmation',order=2)]
    reviews=[dict(review_id='r',family='A',valid_evidence=True,recipe_hash='bad',decision='reject_recipe',delta_vs_matched_parent=-.1)]
    state=summarize('.',reviews)
    assert [j['job_id'] for j in rank_jobs(jobs,state,[])]==['b']
    state['C']=dict(approved_depth=True)
    assert 'c' in [j['job_id'] for j in rank_jobs(jobs,state,[])]
    own=identity(os.getpid(),psutil.Process().cmdline());assert owned_alive(own)
    assert not owned_alive({**own,'create_time':own['create_time']-10})
    assert not owned_alive({**own,'cmdline':['wrong path']})
    print('PASS: resource reserve, CPU headroom, failure ban, depth gate, exact process identity')
if __name__=='__main__':main()
