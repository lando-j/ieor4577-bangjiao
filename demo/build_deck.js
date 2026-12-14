// Final demo deck (DEMO_PLAN.md). One argument per slide: a figure or diagram on the left, a one-line claim as the
// title, two short statements on the right, the spoken script in the speaker notes.
// Usage (from experiments/demo): node build_deck.js   ->  IEOR4577_final_demo.pptx
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require("/Users/landojiao/.claude/skills/synced/e83cee80-1945-4364-bcdc-75269bc664c3_f6392b8f-413d-47dc-b6af-5498067cf28f/pptx/scripts/apply_theme.js");

const FIG = path.join(__dirname, "..", "figures", "demo");
const OUT = path.join(__dirname, "IEOR4577_final_demo.pptx");
const FONT = "Times New Roman";
const NAVY = "172B42", GRAY = "617184", RULE = "E6EBF0", BLUE = "2468C9", ORANGE = "B76823", GREEN = "008A6E";
const TILE = "DDE4EB", TINT = "E9F1FC", GTINT = "DCF2EC";
const THEME = {
  name: "IEOR4577 demo", headFontFace: FONT, bodyFontFace: FONT,
  colors: { dk1: NAVY, lt1: "FFFFFF", dk2: GRAY, lt2: RULE, accent1: BLUE, accent2: ORANGE, accent3: GREEN,
            accent4: "8A9AAD", accent5: TINT, accent6: GTINT, hlink: BLUE, folHlink: GRAY },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                      // 13.33 x 7.5 in, same as the reference deck
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
pres.title = "From 0.147 to 0.389: full-catalog movie recommendation";

const DIVIDER = { line: { x: 8.5, y: 2.1, w: 0, h: 4.2, line: { color: RULE, width: 1 } } };
const FRAME = [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.7, y: 0.38, w: 11.5, h: 0.35, fontFace: FONT, fontSize: 12,
                                bold: true, color: GRAY, charSpacing: 1, margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.8, w: 12.0, h: 0.95, fontFace: FONT, fontSize: 31,
                                bold: true, color: NAVY, margin: 0, align: "left", valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "source", type: "body", x: 0.7, y: 6.9, w: 9.4, h: 0.3, fontFace: FONT, fontSize: 11,
                                color: GRAY, margin: 0, valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "pnum", type: "body", x: 11.7, y: 6.9, w: 1.0, h: 0.3, fontFace: FONT, fontSize: 13,
                                color: GRAY, margin: 0, align: "right", valign: "middle" }, text: "" } },
];
pres.defineSlideMaster({ title: "CONTENT", background: { color: "FFFFFF" }, objects: [DIVIDER, ...FRAME] });
pres.defineSlideMaster({ title: "WIDE", background: { color: "FFFFFF" }, objects: FRAME });
pres.defineSlideMaster({ title: "COVER", background: { color: "FFFFFF" }, objects: [] });

// Speaker notes come verbatim from SCRIPT_spoken.md: one "### <slide number> · ..." section per slide.
const SPOKEN = {};
fs.readFileSync(path.join(__dirname, "SCRIPT_spoken.md"), "utf8").split(/^---$/m).slice(1).join("---")
  .split(/^### /m).slice(1).forEach(sec => {
    const nl = sec.indexOf("\n"), num = sec.slice(0, nl).split(" ")[0];
    SPOKEN[num] = sec.slice(nl + 1).trim();
  });
function spoken(num) { if (!SPOKEN[num]) throw new Error("no spoken script for slide " + num); return SPOKEN[num]; }

// PNG size (to keep each figure's aspect ratio)
function pngSize(f) { const b = fs.readFileSync(f); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }
function figure(slide, name, box = { x: 0.7, y: 2.0, w: 7.5, h: 4.5 }) {
  const f = path.join(FIG, name + ".png"), s = pngSize(f), r = s.w / s.h;
  let w = box.w, h = w / r; if (h > box.h) { h = box.h; w = h * r; }
  slide.addImage({ path: f, x: box.x, y: box.y + (box.h - h) / 2, w, h, objectName: name,
                   altText: name.replace(/^f\d+_/, "").replace(/_/g, " ") });
}
function right(slide, main, sub, mainH = 1.9) {
  slide.addText(main, { x: 9.0, y: 2.25, w: 3.75, h: mainH, fontFace: FONT, fontSize: 21, color: NAVY, valign: "top",
                        margin: 0, isTextBox: true, objectName: "claim" });
  slide.addText(sub, { x: 9.0, y: 2.25 + mainH + 0.3, w: 3.75, h: 4.1 - mainH - 0.3, fontFace: FONT, fontSize: 17,
                       color: GRAY, valign: "top", margin: 0, isTextBox: true, objectName: "detail" });
}
let section = null;
function content({ part, kicker, title, num, source, notes, master = "CONTENT" }) {
  if (part !== section) { pres.addSection({ title: part }); section = part; }
  const s = pres.addSlide({ masterName: master, sectionTitle: part });
  s.addText(kicker.toUpperCase(), { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  s.addText(source, { placeholder: "source" });
  s.addText(num, { placeholder: "pnum" });
  s.addNotes(spoken(num));
  return s;
}
const box = (s, x, y, w, h, fill, name) => s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: name });
const label = (s, t, x, y, w, h, o = {}) => s.addText(t, { x, y, w, h, fontFace: FONT, fontSize: 16, color: NAVY, margin: 0, isTextBox: true, valign: "middle", ...o });
const arrow = (s, x, y, w) => s.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color: GRAY, width: 2.5, endArrowType: "triangle" }, objectName: "arrow" });

// ---------------------------------------------------------------- cover
pres.addSection({ title: "Cover" }); section = "Cover";
{
  const s = pres.addSlide({ masterName: "COVER", sectionTitle: "Cover" });
  s.addText("IEOR 4577 · FINAL DEMO", { x: 0.7, y: 0.9, w: 6, h: 0.35, fontFace: FONT, fontSize: 13, bold: true, color: GRAY, charSpacing: 1, margin: 0, isTextBox: true });
  s.addText("From 0.147 to 0.389", { x: 0.7, y: 1.5, w: 6.2, h: 1.1, fontFace: FONT, fontSize: 44, bold: true, color: NAVY, margin: 0, isTextBox: true });
  s.addText("Full-catalog movie recommendation on the course MovieLens data", { x: 0.7, y: 2.7, w: 5.6, h: 1.1, fontFace: FONT, fontSize: 22, color: NAVY, margin: 0, valign: "top", isTextBox: true });
  s.addText("Recall@20 over all 20,720 movies, scored with score.py", { x: 0.7, y: 4.0, w: 5.6, h: 0.4, fontFace: FONT, fontSize: 16, color: GRAY, margin: 0, isTextBox: true });
  s.addText("Bang Jiao · December 2026", { x: 0.7, y: 6.5, w: 5.6, h: 0.4, fontFace: FONT, fontSize: 15, color: GRAY, margin: 0, isTextBox: true });
  figure(s, "f61_ladder_full", { x: 6.9, y: 1.4, w: 6.0, h: 4.8 });
  s.addNotes(spoken("0"));
}

// ---------------------------------------------------------------- part 1
const P1 = "Part 1   Starting point";
{
  const s = content({ part: P1, kicker: P1, num: "1.1", title: "Rank all 20,720 movies; find the hidden 20%",
    source: "Course README · 126,677 users · 8.69M likes (ratings of 4–5)",
    notes: "Here is the task. Each dev user has 80% of their liked movies visible to us. The other 20% are hidden. For every user I rank the full catalog of 20,720 movies, with no sampled negatives, and take the top 20. The score is recall: how many hidden movies I found, divided by how many were hidden. There are 10,000 dev users I can score against during the term." });
  label(s, "Visible history (80%)", 0.9, 2.15, 3.2, 0.4, { bold: true, fontSize: 18 });
  for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) box(s, 0.9 + c * 0.42, 2.75 + r * 0.36, 0.32, 0.24, TILE, "history");
  arrow(s, 3.55, 3.85, 0.75);
  box(s, 4.45, 2.95, 1.6, 1.8, TINT, "model");
  label(s, "Rank all\n20,720\nmovies", 4.55, 3.05, 1.4, 1.6, { color: BLUE, bold: true, fontSize: 18, align: "center" });
  arrow(s, 6.2, 3.85, 0.55);
  label(s, "Top 20", 6.9, 2.15, 1.4, 0.4, { bold: true, fontSize: 18 });
  for (let i = 0; i < 8; i++) {
    const hit = [0, 2, 5].includes(i);
    box(s, 6.9, 2.75 + i * 0.36, 1.3, 0.26, hit ? GTINT : TILE, hit ? "hit" : "miss");
    if (hit) label(s, "hidden ✓", 6.95, 2.75 + i * 0.36, 1.2, 0.26, { fontSize: 11, color: GREEN, bold: true });
  }
  label(s, "⋮", 7.4, 5.65, 0.4, 0.3, { color: GRAY, align: "center" });
  label(s, "Illustration: one user, three of the hidden movies found", 0.9, 6.15, 7.2, 0.3, { fontSize: 12.5, color: GRAY });
  right(s, "Recall@20 = hidden movies found in the top 20 ÷ number of hidden movies.",
           "126,677 users and 20,720 movies. 10,000 dev users are held out for scoring during the term.");
}
{
  const s = content({ part: P1, kicker: P1, num: "1.2", title: "Week one: popularity 0.147, Item-KNN 0.257, EASE 0.355",
    source: "dev Recall@20, 10,000 users · LOG 0–2",
    notes: "In the first week I built three models. Recommending the most popular movies gives 0.147, matching the README. Item-KNN with cosine similarity gets 0.257. Then EASE, a linear item-to-item model with a closed-form solution, jumps to 0.355, already past the 0.30 that the README calls a decent first model. Because it was so strong so early, EASE became my baseline. The goal in my proposal was to beat it by 0.01." });
  figure(s, "f12_ladder_early");
  right(s, "EASE, a closed-form linear model, more than doubled popularity and became the baseline to beat.",
           "Proposal goal: +0.01 over EASE, i.e. 0.365.");
}
{
  const s = content({ part: P1, kicker: P1, num: "1.3", title: "Models over-recommend popular movies, and that is rational",
    source: "dev, EASE top-20 by popularity band · runs/popularity_report.md · LOG 4, 11, 12",
    notes: "My first idea was popularity bias. EASE spends about half of its top-20 slots on the hundred most popular movies, but only about 31% of the hidden movies are there. So I tried discounting popular movies and calibrated reranking. Neither helped: at most plus 0.002, inside the noise. The right panel shows why. A slot spent on a popular movie hits most often, so leaning on popularity is the rational choice for recall. That told me to change the model, not to post-process its output." });
  figure(s, "f13_popularity");
  right(s, "EASE spends 51% of its slots on the 100 most popular movies; only 31% of answers are there.",
           "But those slots hit most often. Popularity discounts and calibrated reranking gained at most +0.002.");
}
{
  const s = content({ part: P1, kicker: P1, num: "1.4", title: "The 0.04 gap to the papers was the metric, not the model",
    source: "dev, same predictions under both definitions · NOTES.md · LOG 9",
    notes: "Next, my Mult-VAE seemed 0.04 short of the 0.395 in the paper. I spent a while on this and found the gap was the metric. The papers divide hits by the smaller of 20 and the number of hidden movies. The course divides by the number of hidden movies. On the same predictions, the paper version is about 0.04 higher. Under the paper metric my models match the published numbers, so from here on I report both, and compare to the literature only on the paper metric." });
  figure(s, "f14_metric");
  right(s, "Papers divide hits by min(20, n); the course divides by n.",
           "In the paper metric my RecVAE scores 0.417, in line with the published 0.414. I report both from here on.");
}
{
  const s = content({ part: P1, kicker: "Part 1   Evaluation", num: "1.5", title: "Every choice on validation users; dev scored once, with a CI",
    source: "common.val_split · paired bootstrap over users, 2,000 resamples · LOG 13–14",
    notes: "Before the bigger models, I fixed the evaluation. Tuning weights and epochs on dev and then reporting dev makes the number optimistic. So I held out 5,000 training users, hid 20% of each user's movies, and made every choice on them. Dev is scored once per final model, and every comparison comes with a paired bootstrap 95% confidence interval over users. I re-checked the EASE baseline this way: choosing lambda on validation gives the same model, so the baseline stands." });
  const steps = [["5,000 validation users", "training users, 20% of each hidden", TINT, BLUE],
                 ["Choose everything", "weights, epochs, features, λ", TINT, BLUE],
                 ["Score dev once", "10,000 users, per final model", GTINT, GREEN],
                 ["Paired bootstrap", "95% CI over users", GTINT, GREEN]];
  steps.forEach(([h, d, fill, col], i) => {
    const y = 2.15 + i * 1.08;
    box(s, 0.9, y, 6.8, 0.82, fill, "step");
    label(s, `${i + 1}`, 1.1, y, 0.4, 0.82, { fontSize: 20, bold: true, color: col });
    label(s, h, 1.6, y + 0.05, 5.9, 0.4, { fontSize: 18, bold: true });
    label(s, d, 1.6, y + 0.42, 5.9, 0.34, { fontSize: 14, color: GRAY });
  });
  right(s, "Tuning on dev and reporting dev overstates results; a held-out set of training users takes that role.",
           "Check: λ re-chosen on validation gives the same EASE baseline, −0.0002 [−0.0010, +0.0006].");
}

// ---------------------------------------------------------------- part 2
const P2 = "Part 2   Neural models";
{
  const s = content({ part: P2, kicker: P2, num: "2.1", title: "Mult-VAE beat EASE only after the KL annealing was slowed",
    source: "validation Recall@20, 5,000 users · Colab L4 · LOG 8, 16",
    notes: "The first neural model was Mult-VAE, a variational autoencoder over each user's movie set. With the default schedule it plateaued at EASE's level. Following the paper's slower KL annealing, it kept improving to 0.3626 on dev, plus 0.0075 over EASE, the first significant single-model gain. The plateau came from annealing too fast, not from the model." });
  figure(s, "f21_annealing");
  right(s, "With the paper's schedule, Mult-VAE reached 0.3626: +0.0075 [+0.0045, +0.0105] over EASE.",
           "The earlier plateau came from annealing too fast, not from the model itself.");
}
{
  const s = content({ part: P2, kicker: P2, num: "2.2", title: "RecVAE: 0.378, +0.023 over EASE",
    source: "dev Recall@20, 10,000 users · recvae.py · LOG 18",
    notes: "Then RecVAE, the best published model on this setup. It adds a composite prior and alternates between encoder and decoder updates. I reimplemented it and trained on Colab: 0.378 on dev, plus 0.023 over EASE with a tight confidence interval. That alone clears my proposal goal of plus 0.01." });
  figure(s, "f22_ladder_recvae");
  right(s, "RecVAE adds a composite prior and alternating encoder and decoder updates to the VAE.",
           "+0.0232 [+0.0199, +0.0262] over EASE: the proposal goal is passed with one model.");
}
{
  const s = content({ part: P2, kicker: P2, num: "2.3", title: "RecVAE wins on short histories, EASE on long ones",
    source: "dev, gain over EASE by history length, 95% CI · runs/breakdown_report.md · LOG 19–20",
    notes: "Where does that gain come from? Breaking users down by history length, almost all of it comes from users with fewer than 50 movies. For heavy users with 200 or more, RecVAE is actually slightly worse than EASE. Two models with different strengths is exactly when blending pays off. I blended RecVAE with EDLAE, a denoising version of EASE, normalizing each model's scores on its top 200 and picking the weight on validation. That gave 0.3828." });
  figure(s, "f23_groups_recvae");
  right(s, "96% of RecVAE's gain over EASE comes from users with fewer than 50 movies.",
           "Blending with EDLAE wins back the long histories: 0.3828, weight chosen on validation.");
}
{
  const s = content({ part: P2, kicker: P2, num: "2.4", title: "Averaging three seeds adds +0.004; more seeds add nothing",
    source: "RecVAE seeds blended with EDLAE · LOG 22, 25, 33",
    notes: "Different random seeds of RecVAE score almost the same, within 0.0005 of each other, but they make different mistakes. Averaging three seeds before blending raised dev to 0.3864. I later trained two more seeds; going from three to five changed validation recall by zero. So three seeds is where averaging saturates, and I did not spend a dev evaluation on five." });
  figure(s, "f24_seeds");
  right(s, "Seeds score almost the same (sd 0.0005) but make different mistakes.",
           "3 seeds: dev 0.3864. 5 seeds: +0.0000 on validation, so dev was not scored.");
}

// ---------------------------------------------------------------- part 3
const P3 = "Part 3   Learned reranker";
{
  const s = content({ part: P3, kicker: P3, num: "3.1", title: "The top 100 candidates hold 55% of the answers",
    source: "dev, candidates from the RecVAE + EDLAE blend · demo_data.py",
    notes: "The next step uses the two-stage idea from the retrieval papers we read. The blend's top 100 movies for a user already contain 55% of the hidden movies. If I could order those 100 perfectly, recall would be 0.67. The blend itself gets 0.383. So there is a lot of room in reordering a short list, and a second-stage model can use richer features for 100 candidates than for 20,000 movies." });
  figure(s, "f31_candidates");
  right(s, "A perfect reorder of these 100 would reach 0.67; the blend's own order gets 0.383.",
           "So the second stage only has to reorder a short list, and can afford richer features.");
}
{
  const s = content({ part: P3, kicker: P3, num: "3.2", title: "Learned reranker: 0.389, +0.034 over EASE, every group better",
    source: "dev, gain over EASE by history length, 95% CI · exp_rerank.py · LOG 24–25",
    notes: "The reranker is a LightGBM lambdarank model on 25 features: each model's score and rank, the seed average and spread, and a few item and user features. It is trained on the 5,000 validation users, whose hidden movies are the labels, with five-fold CV to pick the number of rounds. Dev goes to 0.389, plus 0.034 over EASE. Every history group improves, including the heavy users where RecVAE alone lost to EASE. About half the gain is the seed averaging and half is the learned ranking." });
  figure(s, "f32_groups_reranker");
  right(s, "LightGBM lambdarank on 25 features, trained on the 5,000 validation users: 0.3891, +0.0340 [+0.0311, +0.0369].",
           "About half the gain is seed averaging, half is learned ranking. The top features are model scores and ranks.", 2.3);
}

// ---------------------------------------------------------------- part 4
const P4 = "Part 4   What did not work";
{
  const s = content({ part: P4, kicker: P4, num: "4.1", title: "Eight more ideas; none beat the reranker",
    source: "validation, 5-fold out-of-fold unless noted · 95% paired bootstrap CI · LOG 23, 27–33",
    notes: "After the reranker I tried eight more ideas, each tested on validation with a confidence interval. Weighting users to match the metric, early stopping on the course recall, features about the candidate list as a whole, new base models, a RecVAE trained the way it is tested, test-time inference tricks, more seeds and snapshots, and per-group blend weights. Every interval covers zero, except one: weighting users by one over n made things significantly worse. Since none of the later ideas passed on validation, I never spent a dev evaluation on them." });
  figure(s, "f41_forest");
  right(s, "Each idea was tested with a 95% paired bootstrap CI; none improved significantly.",
           "The only significant result was negative: weighting users by 1/n shifts training toward the noisiest users.");
}
{
  const s = content({ part: P4, kicker: P4, num: "4.2", title: "Even very different models add nothing",
    source: "validation, reranker gain when the model is added as a feature, 95% CI · LOG 28–32",
    notes: "The natural explanation would be that the new signals were too similar to what the reranker already had. This chart says otherwise. On the x-axis is how correlated each new signal is with the current blend. iALS and RP3beta are quite different, at 0.73 and 0.60, and iALS alone scores 0.350, close to EASE. Yet none of them moves the reranker. My reading is that the reranker is limited by its 5,000 training users, not by its features." });
  figure(s, "f42_diversity");
  right(s, "iALS and RP3beta disagree with the blend (r = 0.73 and 0.60), yet add nothing.",
           "The reranker seems limited by its 5,000 training users, not by its features.");
}

// ---------------------------------------------------------------- part 5
const P5 = "Part 5   Evaluation lessons";
{
  const s = content({ part: P5, kicker: P5, num: "5.1", title: "Picking the best epoch on validation flatters itself",
    source: "RecVAE seed 4 (Colab L4) · seeds 3 and 4 · LOG 31, 33",
    notes: "Two lessons about evaluation. First, choosing the best epoch on validation is biased. That epoch is the maximum of fifty noisy scores, so it looks better than it is. Averaging the predictions of the last ten epochs looks slightly worse on validation, but on dev it wins for both seeds I tried: plus 0.0019 and plus 0.0028, both significant. Seed 4's snapshot model, at 0.3817, is my best single RecVAE." });
  figure(s, "f51_snapshot");
  right(s, "The best epoch is the maximum of 50 noisy validation scores, so it looks better than it is.",
           "Averaging the last 10 epochs wins on dev for both seeds tried: +0.0019 and +0.0028, both significant.");
}
{
  const s = content({ part: P5, kicker: P5, num: "5.2", title: "On users the models never saw, the gain holds",
    source: "gain over EASE (λ = 300), 95% CI · validation: reranker out-of-fold · demo_data.py",
    notes: "Second, dev users are not new to my models. Their visible histories were part of RecVAE's training data, while a truly new user's would not be. So I re-measured every step on the 5,000 validation users, whom RecVAE never saw. The gain over EASE barely changes: plus 0.032 for the reranker on unseen users, against plus 0.034 on dev. Only the gains are comparable here, not the absolute levels, since the user sets differ." });
  figure(s, "f52_cold");
  right(s, "Dev users' histories were in RecVAE's training data; the 5,000 validation users were not.",
           "Gain over EASE on unseen users: +0.032 [+0.028, +0.036], against +0.034 on dev.");
}

// ---------------------------------------------------------------- part 6
const P6 = "Part 6   Summary";
{
  const s = content({ part: P6, kicker: P6, num: "6.1", title: "0.389: 2.6× popularity and +0.034 over EASE",
    source: "dev Recall@20, 10,000 users · paper metric for the final model: 0.430",
    notes: "To sum up. I went from 0.147 with popularity to 0.389, which is plus 0.034 over EASE, more than three times my proposal goal, and the gain holds on users the models never saw. The biggest steps were a better VAE, blending models with different strengths, and a learned reranker on a short candidate list." });
  figure(s, "f61_ladder_full");
  right(s, "Biggest steps: a better VAE, blending models with different strengths, a learned reranker.",
           "Final model in the paper metric: 0.430. Gain over EASE on unseen users: +0.032.");
}
{
  const s = content({ part: P6, kicker: P6, num: "6.2", master: "WIDE", title: "What I dropped, what I'd do differently, what's next",
    source: "LOG 4–6, 12, 17, 26 · DEMO_PLAN.md",
    notes: "Last slide: an honest look back. On the left, ideas I tried and dropped. Post-processing EASE, by discounting popular movies, filtering by release date, or calibrating the popularity mix, never gained more than 0.002. Plain z-score blending failed until I normalized on each user's top 200. Time features did nothing, because the holdout is random rather than by date. In the middle, what I would do differently. I fixed the evaluation protocol only in week four, and checked unseen users only at the end. Seeds 0 to 2 were chosen by best epoch, which I now know is biased. And the reranker learns from just 5,000 users. On the right, what comes next: train the reranker on 20,000 or more users, retraining RecVAE without them; use snapshot averages for every seed; and package the whole pipeline as one command for new users. Thank you." });
  const cols = [
    ["Tried and dropped", BLUE, TINT, [
      "Popularity discounts, date filters and calibration on EASE: at most +0.002",
      "Plain z-score blending: EASE's tail dominated, until top-200 normalization",
      "Time and era features: the holdout is random, not by date"]],
    ["What I'd do differently", ORANGE, "F5E9DC", [
      "Validation protocol came in week four; dev was used for tuning before that",
      "Seeds 0–2 were picked by best epoch, which flatters validation",
      "The reranker learns from only 5,000 users"]],
    ["Next directions", GREEN, GTINT, [
      "Train the reranker on 20k+ users, retraining RecVAE without them",
      "Snapshot averages for every seed",
      "One command that scores brand-new users end to end"]],
  ];
  cols.forEach(([head, col, fill, items], i) => {
    const x = 0.7 + i * 4.1;
    box(s, x, 2.05, 3.75, 3.85, fill, "column");
    label(s, head, x + 0.25, 2.25, 3.3, 0.45, { fontSize: 20, bold: true, color: col });
    s.addText(items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1 } })),
      { x: x + 0.25, y: 2.85, w: 3.3, h: 3.5, fontFace: FONT, fontSize: 16, color: NAVY, valign: "top", margin: 0,
        paraSpaceAfter: 12, isTextBox: true, objectName: "items" });
  });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
