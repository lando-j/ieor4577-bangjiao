# Plan (written 2026-11-08)

Goal: beat EASE on dev (0.3551 / best post-processing 0.3577) and move toward Mult-VAE 0.395 and RecVAE 0.414.
Note: the reference numbers come from similar but not necessarily identical data, so 0.414 may not be reproducible; a realistic expectation is Mult-VAE around 0.37–0.40, plus about 0.01 from blending.

## Done
- Popularity baseline 0.1472; Item-KNN 0.2566; EASE (λ=300) 0.3551
- Experiment 1: popularity discount / popularity-weighted regularization, best +0.0018 (within noise)
- Experiment 2: time constraint +0.0009; per-band popularity discount gives no gain
- Conclusion: post-processing EASE's output has hit a ceiling (≈ +0.002); a different model is needed

## Next steps (agreed)
1. Install PyTorch (in the venv; MPS acceleration on the Mac)
2. **Validation**: split 5,000 of the 116k training users off as a validation set for choosing epochs / dropout / β and other hyperparameters; report dev only at the end, to avoid overfitting dev
3. Build Mult-VAE first (20205 → 600 → 200 → 600 → 20205, input dropout, multinomial likelihood, β annealed to ≈ 0.2), then try Mult-DAE as a comparison
4. Add RecVAE's key changes: composite prior, β scaled by each user's interaction count, alternating encoder / decoder training
5. Blend with EASE scores (normalize first, then weight), with bootstrap confidence intervals

## To evaluate
- Whether the three papers in references/papers/Week2/ (two-tower / DSSM / ColBERT) help; see NOTES.md
- Idea 5 (simulate dev's 80/20 split on training users and train a second-stage reranker) can run in parallel

## Constraints (from the README)
- Train only on interactions.csv; no outside data or pretrained embeddings
- Scoring must rank the full catalog; no sampled negatives
- The final grade is on a separate set of 10,000 unseen users

## Additional next steps (2026-11-08)
- RecVAE: paper at references/papers/Week1/RecVAE 2020.pdf, official code https://github.com/ilya-shenbin/RecVAE (not yet read).
  Read the paper and code first, then port the composite prior, user-scaled β and alternating encoder/decoder training into vae.py.
- Mult-VAE check: rerun with the paper's settings (200 epochs, KL annealed linearly over 200,000 updates, β capped at 0.2) to see whether it beats the first version.
- Metrics: see NOTES.md. Report both the course metric and the paper metric (metric_check.py).
