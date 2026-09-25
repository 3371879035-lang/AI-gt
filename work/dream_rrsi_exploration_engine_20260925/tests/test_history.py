from engine.history import History, EditRecord, edit_budget


def test_stall_redirects_to_untried_component():
    h = History(stall_window=3)
    for i in range(3):
        h.append(EditRecord(i, ("time",), f"h{i}", "x", 0.0, 1.0, False))
    d = h.exploration(("time","iron","symbolic"))
    assert d.stalled is True
    assert "iron" in d.untried or "symbolic" in d.untried


def test_edit_budget_expands_when_stalled():
    assert edit_budget(round_index=6, stalled=True) > edit_budget(round_index=6, stalled=False)


def test_pruner_does_not_remove_recent_winner():
    h = History(stall_window=3)
    h.append(EditRecord(0, ("time",), "good", "a", 0.02, 1.0, True))
    assert "time" not in h.prune_set()


def test_history_round_trip_jsonl():
    h=History(stall_window=2)
    h.append(EditRecord(0,("time",),"h","fp",0.01,2.0,True))
    s=h.to_jsonl()
    h2=History.from_jsonl(s, stall_window=2)
    assert h2.records==h.records
