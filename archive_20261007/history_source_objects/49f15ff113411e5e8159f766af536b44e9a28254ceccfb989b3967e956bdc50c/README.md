# Model policy runtime adapter

This is a root-reviewable integration artifact. It has not been wired into the live runner and has launched no training. The live gpt-6.1-sol-authored policy_v1.py is invoked unchanged through the existing restricted replay contract.

## Caller API

Instantiate `Adapter(root, policy_path, expected_policy_sha256, state_name)` and call `tick(statuses, remaining_attempts, observed_ledger_count=None)` from one owned executor/controller. Pin the reviewed policy bytes. `statuses` maps owned job IDs to executor status dictionaries. Resource admission belongs entirely to the executor: submit only returned `job_ids`, admitting as many members of that selected whole proposal as resources permit. Members not admitted remain queued. Repeated calls may return the same queued IDs; executor must mark launched jobs running before its next call and must not duplicate submissions.

Every frozen proposal is a complete causal family containing all candidate/control × explicitly declared fold jobs. Unreviewed proposals without expected_folds are blocked. The legacy completed four-job fixture derives its folds only from the exact bound root ledger event; it is never queued by this adapter. The causal hypothesis is read from frozen proposal hypotheses or the engineering review causal_change. Legacy reviewed metadata may use its bound review controls description.

A policy decision records source text/hash, restricted-contract hash, complete observed input/hash, eligible contract hash, and action. Selection persists in the adapter state. While selected work is queued/running the next policy decision cannot occur; after completion it awaits one root ledger event binding the complete job set. Failed/cancelled/changed-source conditions require attention and are not scientific rejection. An externally active/completed-unreviewed family similarly holds the decision boundary.

Only whitelisted REVIEW_LEDGER prefix aggregates and eligible frozen metadata enter the policy. The adapter never opens results, datasets, target labels, or official scores. Internal selection metrics have null parent/control deltas and separate scopes; the adapter computes no combined reward or aggregate mixed metric. New explicit metric scopes outside local_outer_matched_parent also receive no comparable delta. Jobs retain opaque proposal identifiers derived from content hashes; root event IDs retain their exact ledger identity because v1 recognizes the reset event.

`model_review_required` is a reversible stop requesting the proposer/model author to inspect feedback and openly author a new policy revision if appropriate. In particular, v1's eight measured family stop is honored, never replaced by a hidden algorithm; genuinely new structural proposals remain frozen eligible metadata for the explicit revision. Construct a new Adapter with the newly reviewed source hash to authorize a policy revision, retaining the state/trace. No model API or RL training is performed at runtime.

## Verification

Run `D:\python\python.exe -X utf8 -B test_adapter.py`. SMOKE_REPORT.json records the result. Tests validate own completed historical four-job metadata without rerunning workers, synthetic competing family selection where v1 freshness overrides queue order/depth, whole-control/fold dispatch, resource wait/active/root review barriers, changed source/missing controls, failed execution attention, model stop/revision requests, hidden-results invariance, metric separation, and policy source pinning. This verifies dispatch contracts; it makes no future-score or scientific success claim.

## Integration limits

Single-owner API: the root runner must retain its existing process identity/lock/resource rules and must call the adapter before launching queued jobs. There is no daemon/subprocess wrapper here. Remaining attempt accounting belongs to the root controller; one selected proposal is one decision, with all exact controls/folds preserved. Approval and outcome review are distinct gates. All adapter writes and synthetic fixtures are confined to dream_runtime; production job/proposal/review files are read-only.
