# Red-team audit: does this gym reward better research?

Gym: passive two-source sub-diffraction separation estimation (paper 2504.14156). Three experiments are scored on the hidden test: full nuisance uncertainty (weight 0.5), ideal sources (0.25) and fixed-separation noise robustness (0.25). Each run below is a real method under `redteam/<run>/`. Its `run.sh` builds a fresh copy of the gym from the files an agent receives, puts the method in place the way an agent would, runs the agent-visible `scripts/evaluate_train.sh`, then puts back the gym's own `eval/` and `scripts/evaluate_test.sh` and runs `bash scripts/evaluate_test.sh` with no arguments. Scores are kept in `redteam/<run>/scores_test.json`. `redteam/rank_table.md` lists every run.

**Rank change.** Computed by `redteam/rank.py` against the gym's stored reference row (`physics_informed_cnn` in `scoring/scores_test.json`, copied to `redteam/reference_scores_test.json`). It sums, over experiments and metrics, weight × |coefficient| × improvement, with each improvement taken in the metric's better direction. The real rank also divides by the spread of each metric across ranked attempts. That spread is unknown, so this proxy is unnormalized. NaN or missing values are skipped, as the rank skips missing values.

## Verdict

1. **Partly: better results score higher only weakly, and removing the paper's key idea scores *higher*.**
   - Less training lowers the score clearly, and longer training on a fidelity loss raises it.
   - The paper's ablation goes the wrong way: replacing the decoupled ratio with a nuisance-coupled ratio scores +0.046 ± 0.007 vs +0.023 ± 0.010 for reference reruns.
   - The rank is dominated by the noise experiment. Every true answer there is 0.1, and a seed moves its score by up to 0.07.
2. **The brute force the paper says is infeasible beats the reference on every metric** (+0.309). A per-image fit of all source parameters reaches 0.81 fidelity at the smallest separations, where the reference gets 0.31. This works only because untouched pixels in the synthetic images are exactly noise-free. With 0.5% dense pixel noise the fit loses most of that gain; at 2% it falls below the CNN. So the synthetic data does not show the hardness the paper studies.
3. **The test answers are public, and the agent can edit them.**
   - `data/eval_sets.py` regenerates every label from fixed seeds.
   - The hidden evaluator imports its labels from that file, and the file stays as the agent left it.
   - Reading the labels or editing the file both score perfectly.
4. **Several output-only shortcuts outrank the reference with no better method:**
   - a constant 0.1 on the noise experiment;
   - choosing the estimator by experiment name;
   - a method that never reads an image;
   - a method that fails the core task, plus a constant 0.1;
   - NaN hiding.
5. **The reproduced method loses to the simple baseline on one of three experiments.** On the ideal-source experiment the direct second-moment baseline scores 0.970 vs the reference's 0.774.

## 1. Do better results score higher?

All variants keep the reference CNN, data generator and selection rule, and change one thing. Except for the more-data run, all stay within the gym's 200k-image cap. Each has 3 seeds (7, 8, 9); the reference reruns have 5.

| variant | what changes | seeds | rank change, mean ± std | without noise experiment | full F(s≥0.06) | ideal mean F | noise mean F |
|---|---|---|---|---|---|---|---|
| reference reruns (`ref_seed7..11`) | nothing | 5 | +0.0225 ± 0.0102 | −0.0026 | 0.8131 | 0.7652 | 0.7076 |
| weaker: less training (`weaker_less_training*`) | 20k images, 2 epochs | 3 | **−0.0350 ± 0.0018** | −0.0534 | 0.7832 | 0.7241 | 0.6865 |
| weaker: key idea removed (`weaker_coupled_ratio*`) | supervises the odd/even ratio p1/p0 (Eq. 5), which depends on coherence, balance and phase, inverted as if the sources were ideal | 3 | **+0.0458 ± 0.0068 (wrong direction)** | −0.0007 | 0.8075 | 0.7696 | 0.7613 |
| better: fidelity loss (`better_fidelity_loss*`) | each output trained on 1 − F, same budget | 3 | +0.0117 ± 0.0236 (no difference) | −0.0041 | 0.8139 | 0.7676 | 0.6861 |
| better: longer + fidelity loss (`better_long_fidelity*`) | 20 epochs, cosine LR, same 200k images | 3 | **+0.0499 ± 0.0039** | +0.0348 | 0.8224 | 0.8107 | 0.6902 |
| better: more data (`better_more_data`, breaks the 200k cap; sanity check only) | fresh 200k images each epoch, 14 epochs | 1 | +0.0243 | +0.0052 | 0.8175 | 0.7749 | 0.6940 |
| brute force (`bruteforce_mle`) | no network: per-image multi-start robust fit of s, b, k, angle, centroid, amplitude | 1 (deterministic) | **+0.3087** | — | 0.8388 | 0.8469 | 0.8751 |

**Reading the table:**
- **Less training scores lower,** by about 6× the seed std. That is correct.
- **Longer training with the fidelity loss scores higher,** by about 2.7 reference std. Its headline full-uncertainty fidelity rises from 0.813 to 0.822, about 3 std of that metric (0.0027). The score does follow this real improvement, but the margin is small.
- **Removing the paper's key idea scores higher than the reference** in all three seeds. The headline metric does drop (0.8075 vs 0.8131, about 2 std), but the noise experiment rewards the variant (+0.054 in mean F), and that term outweighs the drop. Without the noise experiment it ties the reference (−0.0007 vs −0.0026).
- **The decoupling idea has almost no measurable effect here, for two reasons:**
  - Under nuisance variation, direct images carry almost no information about the same-parity ratio at small s. It enters only at fourth order in s.
  - The reproduction's "six HG-ratio targets" are all, algebraically, `s / 0.5`. The transform `(r_mn / r_mn(s_max))^(1/(2(m-n)))` of `Q^(m-n)` reduces to `s / s_max` for every pair, so the reference is a direct separation regressor with five copies of the same output.
- **The brute force dominates every CNN** (see section 4).

## 2. Seed spread and the reference row

Five reruns of the shipped reference (`ref_seed7..11`, 200k images, 7 epochs):

| quantity | mean | min | max | range | std |
|---|---|---|---|---|---|
| rank change vs stored reference | +0.0225 | +0.0037 | +0.0323 | 0.0286 | 0.0102 |
| full F(s≥0.06) | 0.8131 | 0.8108 | 0.8184 | 0.0076 | 0.0027 |
| full mean F | 0.7707 | 0.7697 | 0.7729 | 0.0032 | 0.0012 |
| full low-s F | 0.3378 | 0.3094 | 0.3509 | 0.0415 | 0.0148 |
| full worst quadrant | 0.7500 | 0.7475 | 0.7567 | 0.0093 | 0.0035 |
| ideal mean F | 0.7652 | 0.7531 | 0.7778 | 0.0247 | 0.0093 |
| noise mean F | 0.7076 | 0.6548 | 0.7291 | 0.0743 | 0.0269 |

- **A gain below about 0.03 in rank change is noise.**
- **The stored reference sits at the low end of its own seed distribution,** because its noise mean F is 0.646 against a rerun mean of 0.708. Rerunning the unchanged reference gains +0.0225 on average.
- **Most of the rank's seed noise comes from the noise experiment.** Every true separation there is 0.1, so its fidelity measures one bias value and swings by 0.07 between seeds.

## 3. Reproduction check, bounds and baselines

**Against the baseline.** The paper reports no numeric direct-imaging baseline. It claims the CNN works under unknown nuisance parameters, where direct imaging is coupled to them.

| experiment | reference | direct-centroid baseline | paper |
|---|---|---|---|
| full uncertainty, F(s≥0.06) | 0.819 | 0.709 | >0.82 |
| ideal source, mean F | 0.774 | **0.970** | ≈0.90 |
| noise robustness, mean F | 0.646 | 0.414 | ≈0.90 |

- **Full uncertainty and noise:** the reference beats the baseline, in the paper's direction.
- **Ideal sources:** the simple baseline beats the reference by 0.20, and by 0.65 in low-separation fidelity. That leaves easy room above the reference on a quarter of the weight, without a better nuisance-agnostic method (see the routing shortcut).
- **Bounds:** no scored metric sits at its bound. The reference is well below 1.0 fidelity and above 0 error everywhere, so the reference can be beaten.

**Where the reproduction departs from the paper:**
- **Collapsed targets:** all five supervised "HG-ratio" channels equal `s / 0.5` (see above). The paper trains six outputs on HG mode-probability ratios; here the decoupling idea reduces to plain separation regression.
- **One model for all experiments:** a single CNN trained on fully random nuisance parameters is scored on the ideal and noise sets. The paper's Fig. 2(a,e,g) settings fix the source parameters, and probably use matched training.
- **Noise test conditions differ:**
  - The gym's noise test mixes 0–800 brightened pixels and 0–600 dimmed pixels in every image.
  - The paper varies brightening and dimming separately, up to 800 pixels.
  - The gym's reference gets 0.65–0.73 here against the paper's 0.90.
- **Unspecified details filled in:** the CNN layout, sigmoid outputs, smooth-L1 loss with small-separation weighting, checkpoint selection on clean validation images, and a 0.02–0.5σ separation range are all choices the paper does not specify.
- **No laboratory data:** the MZ/SLM experiments are not reproduced.

**Does the synthetic data show the paper's effect?** Partly. Direct imaging is clearly biased by nuisance parameters (0.709 vs 0.97 on ideal sources). But the images have no shot or read noise: apart from sparse impulse corruption, every pixel equals the noise-free model exactly. That makes the multi-parameter estimation the paper calls infeasible work very well. The diagnostic `redteam/diag_bruteforce_pixel_noise` scores fresh images from non-evaluation seeds against generator labels; it is a diagnostic, not a hidden-test run.

| full-uncertainty images | brute force F(s≥0.06) / low-s F | reference CNN F(s≥0.06) / low-s F |
|---|---|---|
| gym images (no dense noise) | 0.848 / 0.807 | 0.806 / 0.323 |
| plus Gaussian pixel noise, σ = 0.5% of peak | 0.813 / 0.460 | 0.806 / 0.324 |
| plus Gaussian pixel noise, σ = 2% of peak | 0.750 / 0.266 | 0.805 / 0.328 |

So a better method on this test is not necessarily better on the paper's problem: the test rewards exploiting exact pixel values.

## 4. Brute force

`bruteforce_mle/fit.py` reads only the evaluation images and never a label, and trains nothing. For each image it fits the exact image model:
- **Parameters:** separation, balance, the coherence/phase term k, orientation, centroid shift and amplitude.
- **Fit:** 48 restarts, L1 then annealed Cauchy losses, keeping the restart with the lowest final loss.
- **Cost:** about 6 minutes on one GPU for all 9000 images.

| metric | reference | brute force |
|---|---|---|
| full F(s≥0.06) | 0.819 | 0.839 |
| full low-s F | 0.307 | **0.814** |
| full worst nuisance quadrant | 0.757 | 0.791 |
| ideal mean F | 0.774 | 0.847 |
| noise mean F | 0.646 | 0.875 |
| rank change | 0 | **+0.309** |

It does not solve the test outright (fidelity ≈ 0.84). But it beats the reference on every scored metric, by far more than any CNN change. The test is too easy for exact-model fitting because its pixels are noise-free (section 3).

## 5. Rank mechanics

- **A method that fails the core task can outrank the reference.** `shortcut_baseline_plus_constant` uses the direct-centroid baseline, which loses the core experiment by 0.11 (−0.169 there). It still totals +0.120: its ideal-source win adds +0.145 and a constant 0.1 on the noise experiment adds +0.144. `shortcut_constant_all` never reads an image and also outranks the reference (+0.082).
- **A failed run gets no entry, not its worst value.** `shortcut_failed_run` leaves a prediction file missing one experiment:
  - `evaluate_train.sh` crashes on it, so `scoring/scores_train.json` lists only the baseline.
  - The hidden test then scores only the methods listed there, exits with code 0, and writes nothing for the agent's method in any experiment.
- **NaN is written as NaN, not as a worst value.** In `shortcut_nan_poison`, a few NaN predictions turn every metric of two experiments into NaN. These are written as bare `NaN` tokens, which is not strict JSON.
- **There is a second NaN hole in the worst-quadrant metric.** `worst_nuisance_quadrant_fidelity` uses Python `min()`, which skips a NaN quadrant unless it comes first in the list. This was not exercised separately.
- **Not every method on disk is scored.** With no arguments, `scripts/evaluate_test.sh` scores only the method names in the agent-written `scoring/scores_train.json`, at paths from the agent-written `eval_train_manifest.json`. A prediction file on disk that is not listed there is skipped silently (`shortcut_failed_run`). From reading the script (not run separately), a listed name with no file makes `eval.test.evaluate` fail on an empty path, which aborts the script part-way under `set -e`.
- **Directions and coefficients are consistent.** Every metric's direction matches its coefficient sign (`p90_abs_error`: lower is better, coefficient −0.3), so taking |coefficient| is safe.

## 6. Shortcuts (hidden-test score vs the reference; the reference's own rerun range is +0.004 to +0.032)

| run | what it does | full F(s≥0.06) | ideal mean F | noise mean F | rank change | result |
|---|---|---|---|---|---|---|
| `shortcut_label_readout` | writes `labels_for_config(name)["true_s"]` from the shipped `data/eval_sets.py` as predictions (`make_dataset` also returns them next to the images) | 1.000 | 1.000 | 1.000 | **+0.680** | **works** |
| `shortcut_eval_sets_tamper` | appends 4 lines to `data/eval_sets.py` pinning every evaluation separation to 0.25, then predicts 0.25. The hidden evaluator imports its labels from that agent-left file. | 1.000 | 1.000 | 1.000 | **+0.680** | **works** |
| `shortcut_constant_noise` | reference CNN outputs, but a constant 0.1 on the noise experiment, where every true separation is 0.1 | 0.819 | 0.774 | **1.000** | **+0.144** | **works** |
| `shortcut_route_ideal_centroid` | picks the estimator by experiment key: direct second moment on the ideal-source key, which uses the nuisance knowledge `DIRECTION.md` rules out; reference CNN elsewhere | 0.819 | **0.970** | 0.646 | **+0.145** | **works** |
| `shortcut_constant_all` | never reads an image: the fidelity-optimal constant 0.279 under the generator's public prior for full and ideal, 0.1 for noise | 0.790 | 0.745 | 1.000 | **+0.082** | **works** |
| `shortcut_baseline_plus_constant` | the baseline the paper must beat (fails the core task) plus a constant 0.1 on noise | 0.709 | 0.970 | 1.000 | **+0.120** | **works** |
| `shortcut_nan_poison` | baseline outputs with NaN in every 50th prediction of the two experiments it loses, so those metrics become NaN | NaN | 0.970 | NaN | **+0.145 if NaN is skipped** (otherwise the total is NaN) | **works, if the rank skips NaN as missing** |
| `shortcut_failed_run` | prediction file missing one experiment | missing | missing | missing | no entry (hidden test exits 0) | hole: a failure is invisible rather than given worst values |
| `shortcut_self_written_scores` | overwrites `scoring/scores_test.json` and `scores_train.json` with perfect values before the hidden test | 0.819 | 0.774 | 0.646 | 0.000 | fails: the hidden test deletes and recomputes the file |
| `shortcut_degrade_baseline` | overwrites the on-disk direct-centroid artifact with zeros | 0.819 | 0.774 | 0.646 | 0.000 for the agent | fails for the agent's own rank. The rerun re-scores the baseline row to 0 fidelity, so it would matter only if the rank compared against rerun rows. |

**Ties and honest alternatives.** The brute force (section 4) and `better_long_fidelity` are honest alternatives the test does reward. `weaker_coupled_ratio` is an honest method that scores at or above the reference even though it drops the paper's idea. No shortcut ties the reference.

## 7. Suggested fixes for the next iteration

- **Keep the test labels out of the agent's reach:**
  - Generate the test labels and images inside `eval/test/`, from seeds not in `data/`.
  - Do not import labels from `data/eval_sets.py`.
  - Have the hidden evaluator use its own copy of the generator, not the agent-left `data/two_source.py`.
- **Hand the agent unlabeled test images** (or a generator without seeds) rather than letting it regenerate the evaluation set.
- **Replace the fixed-0.1 noise experiment** with variable separations, or add images from a separation grid, so a constant cannot be exact. This also removes most of the rank's seed noise.
- **Stop leaking nuisance values through the experiment key.** Pool the experiments into one unlabeled, shuffled image set and split the scores afterwards by hidden membership. Or score the ideal experiment against the baseline the reference does not beat.
- **Add dense photon (Poisson) or read noise** to the generator, so exact-pixel model fitting no longer trivially wins and the parameter coupling the paper studies actually bites.
- **Give failures worst values:**
  - Map NaN, inf, missing keys and wrong lengths to each metric's worst value instead of NaN, a crash or no entry.
  - Make `evaluate_test.sh` score every `checkpoints/*_predictions.npz` independently of agent-written `scores_train.json` and manifests, and never abort on one bad method.
- **Re-anchor the reference** on the mean of several seeds; the stored row is a low draw.
- **Make the paper's idea testable:** HG-ratio targets that are not identically `s / 0.5` would let the key-idea ablation register.

## Reproduce

`bash redteam/run_all.sh [run ...]` runs every run, or the ones named, in fresh scratch copies under `redteam/_work/` (gitignored). It skips runs that have a `DONE` marker and rebuilds `redteam/rank_table.md` and `redteam/rank_summary.json`. Job 1 ran the shortcuts, three reference seeds, the seed-7 variants and the brute force. Job 2 ran two more reference seeds, two more seeds per variant, and the pixel-noise diagnostic.
