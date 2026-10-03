"""Tiny stdlib-only synthetic policy checks; no tensor imports or datasets."""
from frontier_decision import decide

def main():
    assert decide([])['decision']=='STOP_THIS_FRONTIER'
    assert decide([dict(status='running')])['decision']=='STOP_THIS_FRONTIER'
    valid=decide([dict(status='completed',local_delta=-0.1)])
    assert valid['dispatch']==[] and not valid['training_authorized']
    assert not valid['noise_floor_established'] and not valid['exhaustive_architecture_search']
    # Synthetic positive aggregate is not license to repeat a covered mechanism.
    assert decide([dict(status='completed',local_delta=1.0)])['dispatch']==[]
    print('PASS: synthetic bounded-stop contracts; no training or source changes elsewhere')

if __name__=='__main__': main()
