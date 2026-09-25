# Dream-RSI × RRSI exploration-policy engine

Milestone 1 implements a competition-specific exploration-policy layer. It does **not** train or submit a new furnace model and does not change the official current-best pointer.

## Commands

```bash
PYTHONPATH=. python -m engine.cli import-history --source config/history_sources.json --output results/bootstrap_pool.json
PYTHONPATH=. python -m engine.cli dream --pool results/bootstrap_pool.json --output results/dream_report.json --markdown results/DREAM_REPORT.md --seed 260925 --candidates 256
PYTHONPATH=. python -m engine.cli verify
PYTHONPATH=. pytest -q
```

## Boundaries

- Replay sees only realized history; unexecuted proposals remain unknown.
- Historical partial reports never fabricate missing launch order or parents.
- Policy mutation reserves budget for aggressive and independent-origin search.
- RRSI critic blocks leakage/duplicates/pruned machinery, not distance from the incumbent.
- Official leaderboard outcomes are descriptive history, not pre-submission hidden-label estimates.
