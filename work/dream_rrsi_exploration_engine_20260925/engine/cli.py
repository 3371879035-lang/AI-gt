from __future__ import annotations
import argparse, json
from pathlib import Path
from .schema import Policy
from .history import History, EditRecord
from .import_history import build_bootstrap_pool, save_pool, load_pool
from .dream import dream
from .replay import replay_pool


def _history_from_pool(pool):
    h=History(stall_window=4)
    i=0
    for t in pool:
        for n in t.nodes:
            if n.status=='unknown' or n.score_gain is None:
                continue
            h.append(EditRecord(i,(n.proposal_component,),n.hypothesis,n.fingerprint,float(n.score_gain),float(n.cost),bool(n.score_gain>=0.001)))
            i+=1
    return h


def cmd_import(args):
    pool=build_bootstrap_pool(args.source)
    save_pool(pool,args.output)
    print(json.dumps({
        'trees':len(pool),
        'partial_trees':sum(t.history_quality=='historical_partial' for t in pool),
        'realized_nodes':sum(n.status!='unknown' for t in pool for n in t.nodes),
        'unknown_nodes':sum(n.status=='unknown' for t in pool for n in t.nodes),
        'output':str(args.output),
    }))


def _write_md(report, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    winner=next(c for c in report.candidates if c.policy.policy_id==report.winner_policy_id)
    incumbent=next(c for c in report.candidates if c.policy.policy_id==report.incumbent_policy_id)
    lines=[
        '# Dream replay report','',
        f'- simulator trees: {report.simulator_tree_count}',
        f'- partial trees: {report.partial_tree_count}',
        f'- candidate policies: {len(report.candidates)}',
        f'- incumbent policy: `{report.incumbent_policy_id}` objective `{incumbent.objective:.6f}`',
        f'- winning policy: `{report.winner_policy_id}` objective `{winner.objective:.6f}`','',
        'Replay uses only realized historical nodes. Unknown proposals are not assigned synthetic outcomes.',
        *([f'- limitation: {x}' for x in report.limitations] if report.limitations else []),
    ]
    path.write_text('\n'.join(lines))


def cmd_dream(args):
    pool=load_pool(args.pool)
    incumbent=Policy.default()
    h=_history_from_pool(pool)
    report=dream(pool,incumbent,h,args.seed,args.candidates)
    out=Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(report.to_dict(),indent=2,sort_keys=True))
    if args.markdown:
        _write_md(report,Path(args.markdown))
    print(json.dumps({
        'trees':report.simulator_tree_count,
        'candidates':len(report.candidates),
        'incumbent':report.incumbent_policy_id,
        'winner':report.winner_policy_id,
        'output':str(out),
    }))


def cmd_verify(args):
    source=Path(__file__).resolve().parents[1]/'config'/'history_sources.json'
    pool=build_bootstrap_pool(source)
    incumbent=Policy.default()
    rr=replay_pool(pool,incumbent,seed=260925)
    assert all(n.status=='unknown' and n.score_gain is None or n.status!='unknown' for t in pool for n in t.nodes)
    assert rr.policy_id==incumbent.policy_id
    print(json.dumps({'ok':True,'trees':len(pool),'observed':len(rr.observed_node_ids),'unknown_nodes':sum(n.status=='unknown' for t in pool for n in t.nodes)}))


def main(argv=None):
    ap=argparse.ArgumentParser()
    sp=ap.add_subparsers(dest='cmd',required=True)
    p=sp.add_parser('import-history'); p.add_argument('--source',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.set_defaults(fn=cmd_import)
    p=sp.add_parser('dream'); p.add_argument('--pool',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--markdown',type=Path); p.add_argument('--seed',type=int,default=260925); p.add_argument('--candidates',type=int,default=256); p.set_defaults(fn=cmd_dream)
    p=sp.add_parser('verify'); p.set_defaults(fn=cmd_verify)
    a=ap.parse_args(argv); a.fn(a)

if __name__=='__main__': main()
