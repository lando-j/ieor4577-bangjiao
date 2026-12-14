# Experiment notes

The results table is [RESULTS.md](RESULTS.md) (rows are appended by the scripts). Environment: a Python venv with
numpy / scipy / pandas (later also torch and lightgbm); run `python <script>` from this directory.

## Files

| File | Purpose |
|---|---|
| common.py | Load data, build the sparse matrix, top-k, recall evaluation, write prediction files |
| log.py | Append one experiment row to RESULTS.md |
| knn.py | Item-KNN (cosine) |
| ease.py | EASE, sweeping λ |
| diag.py | Diagnostics (by history length and popularity band; date structure) |
| exp_debias.py | Experiment 1: reduce popularity bias |
| pred_best_exp1.csv | Best predictions at the time (checked with the official score.py: see below) |

## Diagnostics (diag.py)

- Recall ceiling (perfect recommendations) is 0.9156; long-history users score low mainly because they have more than 20 labels, not because of the model.
- Labels by popularity rank: 45% are ranked beyond 500, where EASE's hit rate is under 8%; recommendations cover only 2,305 movies.
- Dates are not useful: the median user has all interactions on a single day (bulk import), and the held-out 20% is a random sample, not a time split.
- Only 0.05% of label movies never appear in training.

## Experiment 1: reduce popularity bias (2026-10-26)

| Method | Best setting | Recall@20 |
|---|---|---|
| EASE baseline | λ=300 | 0.3551 |
| Post-processing: score / pop^α | α=0.1 | **0.3569** |
| Popularity-weighted regularization reg_j = λ + a·pop_j | λ=300, a=0.2 | 0.3561 |

Conclusions:
- The post-processing discount does lift long-tail hits (at α=0.3 the hit rate in band 2001+ rises from 0.9% to 7.1%, and coverage from 2,305 to 4,910 movies),
  but the loss in the popular bands is larger: overall recall rises by only 0.0018 at α=0.1 and falls for α ≥ 0.2.
- Popularity-weighted regularization gains even less (+0.0010) and falls as a grows.
- **Debiasing popularity gains very little on this metric**: popularity reflects users' real preferences in this data, so pushing popular movies down trades head hits for tail hits, for a net gain near zero.
  "Low long-tail hit rate" in the diagnostics does not mean "a lot of recoverable recall".
- These gains (+0.001 to 0.002) may be within noise (10,000 users, standard error of recall about 0.002) and should not be treated as real improvements.

## Candidate next steps (at the time)

1. Mult-VAE / Mult-DAE: non-linear, may beat EASE in the middle bands (101–2000); needs PyTorch.
2. Blending: EASE + KNN (+ a VAE later), weighted on normalized scores.
3. Reduce evaluation noise: use several dev subsets or a bootstrap to get confidence intervals before judging ±0.002 differences.

## Experiment 2: time constraint + popularity discount by history length (2026-11-08, exp_time_alpha.py)

**Time constraint (a movie cannot be rated before its release)**
- The constraint holds in the data: "release year > rating year" occurs in only 0.04% of histories and labels, and never by more than a year.
- It filters out about 33% of (user, movie) pairs, but EASE rarely recommends such movies anyway: only 0.60% of the baseline top 20 violate it, and 9.3% of users have at least one in their list.
- Recall 0.3551 -> 0.3560 (+0.0009). A looser margin gains less (+1 year: 0.3555, +2 years: 0.3552).
- Conclusion: the constraint is correct, but the free gain is tiny, because co-occurrence already encodes "what people of this era watch".

**Popularity discount α per history-length band**
- 6 bands (history 4–11 / 12–19 / 20–30 / 31–51 / 52–96 / 97+), α swept over [-0.2, 0.4] in each.
- Every band's best α is between 0 and 0.1; there is no "short histories prefer popular, long histories prefer the tail" difference.
  Even the gap between α=-0.2 (more popularity) and α=0.3 has the same single-peaked shape, with the bands nearly parallel.
- 2-fold cross-fitting (half the users choose α, the other half evaluate): 0.3560, identical to a uniform α=0 (difference -0.0000 ± 0.0008).
- Global α=0.1 + time constraint: 0.3577, the best on dev at the time, but only +0.0008 over α=0.1 alone (0.3569), within noise.

**Revised hypothesis**
- We had guessed that "long-history users have more long-tail labels, so they need a different popularity tilt". The data does not support this: the best α is the same in every band.
  Long-history users score low because they have more labels, a ceiling effect (see diagnostics), not a ranking-strategy problem.
- So far, post-processing on top of EASE (popularity discount, time filter) adds about +0.002 in total, essentially a ceiling.
  Further gains need a different model (non-linear / blending / reranking), not adjustments to EASE's output.

## Environment note
- The venv was wiped once between sessions; to rebuild:
  `python3 -m venv <dir>/venv && <dir>/venv/bin/pip install numpy scipy pandas`

## Paper review: references/papers/Week2/ (2026-11-08)

Read pages 1, 3, 4 and 5 of the two-tower paper (Yi et al., RecSys '19: problem setup, in-batch softmax + logQ correction, Algorithms 1–3);
only the first page of DSSM and the abstract of ColBERT. Conclusion: **of little help for this task; not implemented separately.**

- The two-tower paper addresses sampling bias when "the catalog is huge, data is streaming, and a full softmax is impossible". Here the catalog is only 20k movies and fixed,
  so a full softmax (batch 500 × 20k) is cheap, and Mult-VAE already uses one; item frequencies can be counted directly, so the streaming estimates of Algorithms 2/3 are not needed.
- Its structure (user tower = encoding of the history, item tower = item vectors, dot-product scoring) ≈ Mult-DAE: the encoder sees the history and the decoder is a dot product. Already covered by the plan.
- A small trick worth borrowing (in the VAE stage, cheap): L2-normalize user and item vectors and add a temperature τ (the paper reports it helps training and retrieval quality).
- Not done for now: genre/title features in the item tower (they mainly help the long tail, which the diagnostics show contributes little to recall); DSSM's character-trigram hashing and
  ColBERT's per-token late interaction are text-retrieval techniques with no counterpart here.
- The one interesting idea is ColBERT's "multiple vectors + max-sim", which could map to "one user has several tastes" (multi-interest user representations),
  but the paper offers no collaborative-filtering evidence, so it is a long shot.

## Why did Mult-VAE not reach 0.395? (2026-11-08, after reading Week1/Mult-VAE 2018.pdf)

**Main cause: a different Recall@20 denominator (measured).**
- The paper's definition (Liang et al. 2018, also used by RecVAE): Recall@R = hits / min(R, |held-out set|).
- The course's score.py: hits / |held-out set|.
- 20% of users have more than 20 held-out movies. Under the paper metric their ceiling is 1, under the course metric only 20/n, so the same predictions score higher under the paper metric.
- Recomputing existing predictions with metric_check.py:

| Predictions | Course metric | Paper metric min(20, n) |
|---|---|---|
| EASE (α=0.1, pred_best_exp1.csv) | 0.3569 | **0.3962** |
| First Mult-VAE (vae_base) | 0.3575 | **0.3920** |

- Under the paper metric we are already at 0.392–0.396, level with the paper's Mult-VAE 0.395. **The 0.395 / 0.414 on the README's ladder are paper-metric numbers;
  course score.py numbers cannot be compared with them directly.** Scaling roughly (0.3575/0.3920 ≈ 0.91), RecVAE's 0.414 would be about 0.38 in the course metric (estimate, unverified).
- The data size matches too: 126,677 + 10,000 held back = 136,677 = the number of users in the paper's ML-20M. The item count differs (20,720 vs 20,108)
  and there are somewhat fewer interactions; the data was rebuilt, so it is not identical.

**Secondary causes (unverified, each could be tried):**
1. KL annealing: the paper anneals linearly over 200,000 updates and trains 200 epochs (about 234 updates per epoch, about 47,000 updates); we reached 0.2 in 40 epochs and trained 100.
2. The validation set used to choose the epoch has only 5,000 users (standard error of recall about 0.003); our chosen epoch 50 (0.3385) is within noise of epochs 20–100; the paper selects on NDCG@100.
3. A single run with a single seed; no tuning of dropout / β / width.
4. Our training set also contains the dev users' 80% histories (about 8% more data); the paper uses training users only. The effect should be positive and small.
Settings that match the paper: architecture I→600→200→600→I, tanh, input dropout 0.5, Adam, batch 500, no weight decay for the VAE, L2-normalized input.

**Conclusion on metrics:** from now on, tables report both metrics (the official course metric is primary; the paper metric is for comparison with the literature).

## RecVAE implementation notes (2026-11-23, following the official code, master branch model.py / run.py)
- Encoder: 5 dense residual layers, h_k = LN(swish(W_k h_{k-1} + h_1 + … + h_{k-1})), LayerNorm eps=0.1; input L2-normalized, then dropout 0.5.
- Decoder: a single linear layer, latent → items.
- Composite prior: N(0, I), the old encoder's posterior q_old(z|x), and N(0, e^10 I), mixed with weights [3/20, 3/4, 1/10]; the KL is a Monte Carlo estimate from one z sample.
- KL weight = γ·|x_u| (scaled by each user's number of input items); official ML-20M setting: γ=0.005, 50 outer epochs.
- Alternating training: each outer epoch = 3 encoder passes (dropout 0.5) → old encoder ← current encoder → 1 decoder pass (no dropout, z still sampled); two Adam optimizers, lr 5e-4.
- The official code selects epochs by validation NDCG@100; we use course-metric Recall@20 on validation users (consistent with the other models). The official README notes that master differs slightly from the paper; we follow master.
- Local smoke test (MPS, 100k training users): about 38 s per outer epoch; validation recall 0.3075 after 2 epochs (Mult-VAE at epoch 5: 0.3126).
