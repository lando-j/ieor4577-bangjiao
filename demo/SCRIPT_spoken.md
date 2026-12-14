# Spoken script: IEOR 4577 final demo (about 10 minutes)

Read this out loud while recording. It says the same things as the speaker notes, written the way people talk: shorter sentences, contractions, and no confidence intervals read aloud (they're on the slides).
`[→]` means go to the next slide. `(pause)` means take a breath and let the chart land.
How to say the numbers: "0.389" = "point three eight nine"; "+0.034" = "plus point oh three four".

---

### 0 · Cover (≈ 30 s)

Hi, I'm Bang, and this is my final demo for IEOR 4577.

I stayed on the course MovieLens data all term. The task is simple to state: for each user, rank all twenty thousand movies and see how many of their hidden movies make it into my top 20.

My very first model scored point one four seven. My final one scores point three eight nine. (pause)

In the next ten minutes I'll show how I got there, what didn't work, and what I learned about measuring this honestly.

[→]

### 1.1 · The task (≈ 30 s)

Here's the setup. For every user, we see 80 percent of the movies they liked. The other 20 percent are hidden.

I rank the full catalog, no sampling tricks, and take my top 20. The score is recall: how many hidden movies I found, divided by how many were hidden.

There are ten thousand dev users I can check against during the term.

[→]

### 1.2 · Week one (≈ 30 s)

In the first week I built three models.

Just recommending the most popular movies gives point one four seven, which matches the README. Item-KNN gets to point two five seven.

Then EASE, a linear item-to-item model with a closed-form solution, jumps all the way to point three five five. (pause)

That was so strong, so early, that EASE became my baseline. My proposal goal was to beat it by point oh one.

[→]

### 1.3 · Popularity bias (≈ 35 s)

My first idea was popularity bias.

On the left: EASE spends about half its slots on the hundred most popular movies, but only about a third of the hidden movies are there. So I tried pushing popular movies down, and also calibrating the popularity mix.

Neither helped. At most plus point oh oh two, which is noise.

The right panel shows why. A slot spent on a popular movie hits more often than any other slot. So leaning on popularity is actually the rational move for recall. The lesson was: change the model, don't patch its output.

[→]

### 1.4 · The metric (≈ 30 s)

Next, my Mult-VAE looked about point oh four short of the paper. I spent a while on this, and it turned out the gap wasn't the model. It was the metric.

The papers divide hits by twenty or the number hidden, whichever is smaller. The course divides by the number hidden.

Same predictions, two definitions, and the paper version comes out about point oh four higher. Under the paper's definition, my RecVAE matches the published number. So from here on I report both.

[→]

### 1.5 · Evaluation protocol (≈ 35 s)

Before going further, I fixed my evaluation.

If you tune on dev and then report dev, your number is too optimistic. So I set aside five thousand training users, hid 20 percent of each user's movies, and made every choice on them: weights, epochs, features, everything.

Dev gets scored once per final model, and every comparison comes with a bootstrap confidence interval.

As a sanity check, picking EASE's settings this way gives the same baseline. So the baseline stands.

[→]

### 2.1 · Mult-VAE (≈ 25 s)

The first neural model was Mult-VAE, a variational autoencoder over each user's set of movies.

With the default training schedule, the grey line, it got stuck at EASE's level. With the paper's slower KL annealing, the blue line, it kept climbing, to point three six three on dev.

That was my first real win over EASE. The plateau was the schedule, not the model.

[→]

### 2.2 · RecVAE (≈ 25 s)

Then RecVAE, the best published model for this exact setup. It adds a smarter prior and trains the encoder and decoder in turns.

I reimplemented it and trained it on Colab. It gets point three seven eight on dev, plus point oh two three over EASE. (pause)

That one model already clears my proposal goal, more than twice over.

[→]

### 2.3 · Who it helps (≈ 35 s)

So where does that gain come from?

If you split users by how many movies they've liked, almost all of it comes from users with fewer than 50. For heavy users, 200 movies and up, RecVAE is actually a bit worse than EASE.

Two models that are good at different things: that's exactly when blending pays off. So I blended RecVAE with EDLAE, a denoising version of EASE, with the weight picked on validation. That got me to point three eight three.

[→]

### 2.4 · Seeds (≈ 25 s)

Different random seeds of RecVAE score almost exactly the same, but they make different mistakes.

Averaging three seeds before blending pushed dev to point three eight six.

Later I trained two more seeds. Going from three to five changed nothing on validation, so I didn't even spend a dev evaluation on it. Three seeds is where this saturates.

[→]

### 3.1 · Candidates (≈ 30 s)

The next step borrows the two-stage idea from the retrieval papers we read in class.

Take the blend's top 100 movies for each user. Those 100 already contain 55 percent of the hidden movies. If I could put them in a perfect order, recall would be point six seven. (pause)

The blend's own order gets point three eight three. So there's a lot of room just in reordering a short list.

[→]

### 3.2 · The reranker (≈ 40 s)

So I trained a reranker: LightGBM with a ranking objective, on 25 features. Mostly each model's score and rank, plus a few user and item features.

It learns from the five thousand validation users, where the hidden movies are the labels.

On dev it gets point three eight nine, plus point oh three four over EASE. And every group of users improves, including the heavy users, where RecVAE alone lost to EASE.

Roughly half of that gain is the seed averaging, and half is the learned ranking.

[→]

### 4.1 · What didn't work (≈ 35 s)

After the reranker, I tried eight more ideas, and I want to show you all of them, because they didn't work.

Reweighting users to match the metric, new candidate features, new base models, a RecVAE trained the way it's tested, tricks at test time, more seeds.

Every interval here covers zero, except one: weighting users by one over n made things significantly worse. (pause)

Since none of them passed on validation, none of them got a dev evaluation.

[→]

### 4.2 · Diverse models (≈ 30 s)

You might think the new signals were just too similar to what the reranker already had. This chart says no.

Left to right is how correlated each new signal is with the current blend. iALS and RP3beta are really quite different, and iALS on its own is almost as good as EASE.

None of them moves the reranker. My reading is that the reranker is limited by its five thousand training users, not by its features.

[→]

### 5.1 · Best epoch (≈ 30 s)

Two lessons about evaluation.

First: picking the best epoch on validation flatters itself. That epoch is the best of fifty noisy scores, so of course it looks good.

If you instead average the last ten epochs, it looks slightly worse on validation. But on dev it wins, for both seeds I tried, and both times significantly. That's my best single RecVAE.

[→]

### 5.2 · Unseen users (≈ 35 s)

Second: dev users aren't really new to my models. Their visible histories were in RecVAE's training data. A truly new user's wouldn't be.

So I re-measured every step on the five thousand validation users, who RecVAE never saw.

The gain over EASE barely moves: plus point oh three two on unseen users, versus plus point oh three four on dev. (pause)

The improvement holds up for users the models have never seen.

[→]

### 6.1 · Summary (≈ 25 s)

To sum up: from point one four seven with popularity, to point three eight nine.

That's plus point oh three four over EASE, more than three times my proposal goal, and it holds on unseen users.

The biggest steps were a better VAE, blending models with different strengths, and a learned reranker on a short list.

[→]

### 6.2 · Looking back (≈ 45 s)

And to finish, an honest look back.

On the left, things I tried and dropped. Post-processing EASE never gained more than point oh oh two. Plain z-score blending didn't work until I normalized on each user's top 200. And time features did nothing, because the holdout is random, not by date.

In the middle, what I'd do differently. My validation protocol only came in week four. Seeds zero to two were picked by best epoch, which I now know is biased. And the reranker only has five thousand users to learn from.

On the right, what's next: train the reranker on twenty thousand or more users, use snapshot averages for every seed, and package everything as one command for brand-new users.

Thanks for watching.
