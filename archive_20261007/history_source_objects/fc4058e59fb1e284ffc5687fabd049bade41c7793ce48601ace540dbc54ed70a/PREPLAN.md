# R22: final composition objective, fixed architecture

The user approved continuing the objective-alignment direction after R20/R21.
R21's two-seed pooled projected Attention was below its matched parent by 0.000155
and below the strong matched pipeline by 0.001128. Added/redirected capacity did
not address the deployment objective. Recent Product/Attention training minimizes
expert error, then deployment averages with MDV2. These are different objectives.
This is a falsifiable mismatch hypothesis, not an assertion that it causes the plateau.

## Predeclared comparison

- Exact ProductAugmented reference, seeds 260927/260928, dev0/dev1, unchanged recipe.
- stop_only: same expert gradients, epoch chosen by fixed 0.5 MDV2 + 0.5 expert MAE.
- blend_loss: same mixture MAE for both gradients and epoch selection.
- No architecture, feature, outer split, fixed blend, seed, optimizer or epoch-cap sweep.
- Keep Iron unchanged. Compare candidates to both same-seed Product and the two-seed
  Product mean pipeline; compare blend_loss to stop_only to isolate gradient changes.

Teacher cache construction: full-training 3-fold OOF shared across seeds; for each
seed, 3-fold OOF restricted to inner-training plus one fit on inner-training for the
inner-stop query. Thus 11 MDV2 fits per outer fold, 22 teacher fits total. These are
preparation jobs, not 22 new research hypotheses. Inner-stop labels never train the
inner teachers; outer evaluation labels/features never enter teachers or students.

MDV2 uses the historical fresh caller (V20Y and fixed-seed residual). OOF teachers
see less data than deployment teachers, a known approximation to inspect if it fails.
Teachers are freshly trained, not imported full-data model weights.

## Decisions before new scores

Two mechanisms are a reserved paired ablation, not a competitive automated menu.
History ledger remains cumulative; historical replay retains the existing policy,
and no replay improvement or autonomous policy mutation is claimed. The research
agent authored this objective change after reading R20/R21 feedback. Code/teacher
manifests are frozen before the corresponding fits; all batch results are retained.

Evaluate pooled seed-mean predictions, per-fold/seed changes, expert versus mixture
learning curves and selected epochs. Improvement only in fitted error is a failure.
Mixed or negative results do not authorize a wider blend-weight/epoch search on the
same evaluation rows. Stop this mechanism after the predeclared comparison if it
fails; carry the failure into the next hypothesis rather than quietly deleting it.

All folds are heavily reused development data. No fresh independent confirmation
claim, no official score as search reward, no test-label reconstruction, no RL,
paid API, cloud GPU or automatic competition submission. CURRENT_BEST remains the
user-reported official 96.5067. CPU/memory scheduling is resource-driven.
