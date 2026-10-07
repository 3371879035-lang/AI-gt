# V8 additive-dual — frozen, unscored candidate

Current official best remains V7A 96.3936. No official submission was made by this run.

Four Python workers, one model thread each. Round 1 evaluated 61 model configurations / 135 weighted candidates; round 2 evaluated 36 additive-kernel configurations / 108 weighted candidates. All 243 candidates ran on five development folds (1215 candidate-fold evaluations). Six round-1 finalists received 30 repeat-fold evaluations; two additive finalists received 10. These are our own executable predictor recipes, NOT reproductions or a benchmark of all named RSI frameworks.

## Frozen recipe

- Iron = 0.5 V7A Iron + 0.5 additive-kernel latent Iron.
- Latent target = log(Iron) - 0.35 log(Time); reconstruct with the OLD V7A predicted Time.
- Iron kernel: mean of univariate Gaussian kernels, 13 union features, gamma 1, ridge alpha 0.3.
- Time = 0.5 V7A Time + 0.5 additive-kernel Time.
- Time kernel: mean univariate kernels + 0.25 coal_rate/all_quality product kernel; gamma 1, ridge alpha 0.03.
- Do NOT feed the new Time into the Iron branch: evaluation used the original V7A Time for both.
- Complete V7A ancestry is reconstructed by core.Anchor from training data only. Seeds 42,137,271.

## Results

Development five-fold pooled OOF: V7A 96.289033 -> V8 96.333500 (+0.044467), 5/5 positive.
Frozen-configuration repeat five-fold pooled OOF: V7A 96.293767 -> V8 96.332329 (+0.038561), 5/5 positive.
Repeat-fold gains: +0.036131, +0.069277, +0.039448, +0.026555, +0.021704.

All partitions reuse the historically exposed 2754 training rows. They are stability checks, not independent pristine test sets, and do not justify adding local gain to the official score. Final official score remains unknown.

## Rebuild and use

Actually tested on Python 3.13.5 and the pinned requirements. Existing immutable official CSVs are in ../round2_v2_20260922_96.2534/data/. The scripts below read training files only when training, test features/IDs only when predicting.

```bash
python -m pip install -r requirements.txt
python code/deploy.py train --data-dir ../round2_v2_20260922_96.2534/data --model-dir models_retrained
python code/deploy.py predict --data-dir ../round2_v2_20260922_96.2534/data --model-dir models_retrained --output result.csv
```

The three source modules in code/ provide complete model training and inference, with no precomputed V3/V7A result dependency. Full training was measured at approximately 23 seconds in the execution environment; other hardware may differ.

The 3.9 MB fitted pipeline is supplied in the conversation's complete code/model ZIP. It has NOT been uploaded as binary here; its exact hash is in STATUS.json. Do not confuse a model manifest with the model bytes. The complete research ZIP also contains all search code, frozen grids, row-level OOF predictions, actual fold IDs, failure records and raw metrics.

Final unit tests: 14 passed. Saved-model reload, reordered/single-row inference and perturbation checks passed. The full rebuilt V7A anchor differs from its official reference by at most approximately 1.11e-10. See the full research report for limitations.

References: Dream-RSI https://www.dream-rsi.com/ ; RRSI https://arxiv.org/abs/2609.24972 ; additive kernels https://papers.nips.cc/paper_files/paper/2011/hash/4c5bde74a8f110656874902f07378009-Abstract.html ; kernel ridge https://scikit-learn.org/stable/modules/kernel_ridge.html .
