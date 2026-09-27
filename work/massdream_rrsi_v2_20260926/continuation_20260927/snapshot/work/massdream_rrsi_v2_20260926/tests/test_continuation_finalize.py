from evaluation.continuation_finalize import select_confirmation, admissible_replay_records


def rec(ident,score,iron,time,scope='both',status='completed'):
    return {'id':ident,'status':status,'recipe':{'target_scope':scope,'family':'teacher_calibration'},'outcome':{'delta_score':score,'delta_iron':iron,'delta_time':time}}


def test_specialist_survives_negative_combined_gain():
    rows=[rec('iron',-.01,.005,-.015),rec('net',.001,.001,0,'iron'),rec('time',-.001,0,-.001,'time')]
    selections=select_confirmation(rows)
    assert selections[0]['source_id']=='iron'
    assert selections[0]['deployment_scope']=='iron'
    assert any(s['source_id']=='net' for s in selections)
    assert any(s['source_id']=='time' for s in selections)


def test_unchanged_target_and_failed_results_are_not_winners():
    rows=[rec('failed',9,9,9,status='failed'),rec('copy',0,0,0),rec('time',-.01,0,-.01,'time')]
    selections=select_confirmation(rows)
    assert [s['source_id'] for s in selections]==['time']
    assert all(s['deployment_scope']=='time' for s in selections)


def test_confirmation_never_enters_next_development_replay():
    rows=[{**rec('development',.01,.01,0),'split_role':'development'},
          {**rec('confirmation',.99,.99,0),'split_role':'confirmation'},
          {**rec('unknown',1,1,0),'split_role':'development','status':'unknown_unfinished'}]
    assert [r['id'] for r in admissible_replay_records(rows)]==['development']
