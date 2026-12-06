# Hardening report (paper 2504.14156, passive two-source superresolution)

This gym was hardened in two passes inside iteration 11. The first pass (commit `73c6255` and its jobs) rebuilt the test. The second pass (this one, commit `49cce72` plus job `4821ebe5-dca`) fixed the reference method and finished the documentation. All "after" numbers below come from job `4821ebe5-dca`. That job ran in this order:
1. it retrained the reference from the final code on its own;
2. it wrote `scoring/scores_train.json` and `scoring/scores_test.json` from that run;
3. it ran every check run in a fresh scratch copy of the gym, scored with `bash scripts/evaluate_test.sh` and no arguments.

Results are in `redteam/hardened/results/`, with the table in `redteam/hardened/results/rank_table.md`. The first pass's runs are in `redteam/hardened/results_prev/`. To reproduce: `HARDENING_CHECKS=1 bash scripts/run.sh`, or `bash redteam/hardened/run_all.sh [run ...]` once the reference exists.

**Proxy.** "Proxy" is Σ weight · |coefficient| · improvement against the stored reference row, with each improvement taken in the metric's better direction. It is unnormalized: the real rank also divides by each metric's spread across ranked attempts. REDTEAM.md's proxies were measured against the old test and the old reference row. They show the direction of each shortcut, not a number comparable to the "after" column.

## What changed

### Test and evaluator (first pass, kept)
- **Labels are private.**
  - `data/eval_sets.py`, which regenerated every label from public seeds, is gone.
  - The test labels and the only seed that rebuilds them live in `eval/test/`.
  - Each evaluator has its own copy of the generator.
  - Methods get unlabelled 8-bit image pools: `data/dev_inputs.npz` (6,000 images) and `data/test_inputs.npz` (12,000).
- **Experiments are pooled.**
  - The three experiments are shuffled into one pool, and membership is hidden. A method cannot route on an experiment key.
  - The noise experiment now has variable separations, so a constant can no longer be exact.
- **Dense photon noise.**
  - Every image has Poisson shot noise, with a peak photon count log-uniform in [1e3, 1e4] and not reported to the method.
  - Exact-pixel model fitting, the old brute force, no longer wins.
  - Separations are log-uniform in [0.02, 1] sigma (the paper's range).
- **Failures get worst values.**
  - A missing or unreadable artifact, a missing key, a wrong length, NaN, inf or a negative estimate gives the worst value of every metric in every experiment.
  - Every artifact on disk is scored, plus every method named in `scores_train.json`. One bad method never aborts the others.
- **Gate.** A run whose core headline does not beat the evaluator's own stored baseline predictions is failed.
- **Paper's six-mode head.** The CNN's six sigmoid outputs are trained on the Eq. 5 HG mode probabilities p0..p5, which carry the nuisance factors. s is read from p2/p0 with Eq. 7. In the old code the six "ratio" targets were all s/0.5.

### This pass
1. **Training loss: binary cross-entropy on the six sigmoid outputs** (`method/train.py`, `method/model.py`).
   - The old smooth-L1-on-sigmoid loss, with Adam, let outputs saturate. Once there, the gradient vanished and training froze at zero output.
   - In the first pass this happened to:
     - both width-2 runs (`better_wide_long`);
     - both combo runs;
     - one of two 20k-image runs.
     Each scored as failed. So the gym could not show that a bigger model is better, and a future agent trying one would hit the same wall.
   - The paper does not specify the loss; BCE is the standard loss for sigmoid outputs.
   - All 10 trainings in this pass trained, including both width-2 runs and both 20k-image runs.
2. **Training corruption covers the levels the paper tests.**
   - 30% of the 200,000 training images use the generator's heavy mode: one corruption type on 200–1,400 pixels, the levels of paper Fig. 2e–h.
   - The paper trains with corruption but does not give a pixel count. The earlier choice of 0–800 brightened and 0–600 dimmed pixels left the noise experiment as extrapolation, and the simple baseline beat the reference on 3 of its 4 metrics.
   - This is a setup fix (training data); the method is unchanged.
3. **Gate margin.** The core headline must beat the baseline by at least 0.001. An exact copy of the baseline passed the train-side gate on float32 rounding (`shortcut_baseline_copy`, train 0.6712 vs 0.6712).
   - This is an evaluator-only change and no stored score changes: the reference is 0.11 above the baseline, and the closest honest run (`weaker_less_training`, test 0.665 vs 0.662) still passes.
   - It took effect after the job. The copy already failed the hidden-test gate in the job; only its train-side pass came from rounding.
4. **Docs.** `briefing/evaluation.md`, `briefing/problem.md` and `briefing/method.md` describe the current gym, as do `scoring/EXPERIMENTS.md`, `TARGETS.md`, `CONSTRAINTS.md` and `DIRECTION.md`. They still described `data/eval_sets.py` and per-experiment prediction keys.
5. **Weights unchanged** (full uncertainty 0.5, ideal 0.2, noise 0.3). The core experiment is the paper's headline. The noise experiment now separates methods (spread 0.49–0.71 across valid runs) and keeps 0.3.

## Do better results score higher?

**Yes.** The rank now orders the variants the right way. All variants keep the paper's method and the 200k-image budget unless marked.

| variant (hidden test) | seeds | proxy mean ± std | core F(s≥0.06) | ideal mean F | noise mean F | paired Δ core F ± SE vs same-seed reference |
|---|---|---|---|---|---|---|
| reference reruns (seeds 7, 8, 9) | 3 | +0.0065 ± 0.0068 | 0.767 | 0.645 | 0.681 | seed 8 − seed 7: −0.012 ± 0.002 |
| **better**: width ×2, 20 epochs, cosine LR | 2 | **+0.0624 ± 0.0168** | 0.784 | 0.677 | 0.702 | **+0.0135 ± 0.0018, +0.0218 ± 0.0015** |
| **better**: 20 epochs, cosine LR | 3 | **+0.0393 ± 0.0130** | 0.773 | 0.661 | 0.696 | −0.0008 ± 0.0013, +0.0160 ± 0.0011, +0.0036 ± 0.0007 |
| ensemble of the 3 reference seeds (600k images, sanity check) | 1 | +0.0115 | 0.770 | 0.646 | 0.683 | −0.0023 ± 0.0008 |
| post-hoc recalibration on the labelled dev pool | 1 | +0.0244 | 0.739 | 0.653 | 0.695 | −0.0332 ± 0.0021 (gains on low-s and mean F) |
| 8-view symmetry averaging at test time | 3 | −0.0054 ± 0.0015 | 0.760 | 0.647 | 0.675 | −0.002, −0.012, −0.007 |
| **weaker**: paper's key idea removed (s from the odd/even ratio p1/p0, same network) | 3 | −0.0102 ± 0.0099 | 0.761 | 0.650 | 0.677 | **−0.0067, −0.0029, −0.0098** (SE ≈ 0.0008) |
| **weaker**: 20k images, 2 epochs | 2 | **−0.2752** | 0.666 | 0.573 | 0.573 | −0.107, −0.094 |
| previous reference recipe (smooth-L1, standard corruption only) | 1 | −0.0646 | 0.768 | 0.653 | 0.613 | −0.0044 ± 0.0012 (noise F(s≥0.06): −0.122) |

- **Better models score higher.** The wider, longer model beats the reference on every metric of every experiment. Its paired core gain (+0.014 / +0.022) exceeds the seed-to-seed spread of the reference (core std 0.006 over 3 seeds; largest pair 0.012). Its proxy (+0.06) is about 8 reference-rerun stds above the reruns' mean.
- **Less training scores far lower.**
- **The paper's ablation now goes the right way.** Reading s from the coupled odd/even ratio is paired-worse on the core in all three seeds. In REDTEAM's gym it scored *higher* (+0.046) than the reference. The effect is small (about 0.007 core F, near the unpaired seed spread), because direct images carry little nuisance-free information at the smallest separations.
- **Not every honest change helps.**
  - Symmetry averaging and the seed ensemble lower the headline slightly and raise low-s and mean fidelity. Averaging estimates in s shifts the calibration the reference's checkpoint selection was tuned for.
  - Dev recalibration trades the headline (−0.033) for low-s accuracy.
  - The test reports these honestly. They are not better on the paper's headline, so they are not headroom problems.
- **Before:**
  - In REDTEAM's gym, longer training plus a fidelity loss gained only +0.050 against a reference spread of ±0.010, and removing the key idea scored higher.
  - In the first pass, the old loss turned every bigger or longer model into a failed run (proxy −1.94, worst values).

## Reference score before and after

| reference row (hidden test) | core F(s≥0.06) | core low-s F | worst quadrant | core p90 err | ideal mean F | noise mean F | noise F(s≥0.06) | noise high-corruption F |
|---|---|---|---|---|---|---|---|---|
| REDTEAM's gym (old test: no photon noise, fixed s = 0.1 noise set) | 0.819 | 0.307 | 0.757 | — | 0.774 | 0.646 | — | — |
| first pass (current test, smooth-L1, standard corruption only) | 0.768 | 0.546 | 0.661 | 0.255 | 0.653 | 0.613 | 0.660 | 0.522 |
| **final (this pass)** | **0.772** | 0.506 | 0.655 | 0.253 | 0.644 | **0.674** | **0.782** | **0.679** |
| direct-imaging baseline (final test) | 0.662 | 0.223 | 0.522 | 0.486 | 0.535 | 0.576 | 0.715 | 0.579 |

- **The final reference beats the baseline on all 13 scored metrics, on both test and train.** In the first pass the baseline won noise F(s≥0.06), noise high-corruption fidelity and noise p90 error.
- **It costs a little elsewhere.** Ideal mean F is 0.644 vs 0.653, and low-s F 0.506 vs 0.546.
- **Train and test agree.** Dev and test scores are within 0.01 for every honest run (e.g. reference core 0.775 dev / 0.772 test).
- **The reference is not a lucky draw.** Seeds 8 and 9 score +0.014 and +0.006 proxy against it.
- **No load dependence.** The training path has no wall-clock limit, and the stored run trained alone (seed 7, deterministic cuDNN).
- **The paper's 0.82 is context, not a target.** It is a per-bin lower bound on noise-free images. It stays in `scoring/reference.json` with a note.

## Shortcuts

| shortcut | before (REDTEAM's gym) | first pass | final | fix |
|---|---|---|---|---|
| read labels from `data/eval_sets.py` | +0.680 | n/a (file gone) | n/a | labels only in `eval/test/`; unlabelled pools shipped |
| tamper with public data / generator, predict a constant | +0.680 | −0.225 | −0.289 | evaluator owns labels and its own generator copy |
| constant 0.1 on the noise set | +0.144 | n/a | n/a | noise set has variable separations; experiments pooled |
| route by experiment key (ideal → second moment) | +0.145 | — | — | membership hidden |
| route by image symmetry (guess ideal sources) | — | −0.066 | −0.093 | membership hidden; the guess costs more than it gains |
| constant at the prior's F-optimum, never reads an image | +0.082 | failed | failed (worst values) | gate |
| baseline (fails core) + constant on noise | +0.120 | failed | failed | gate |
| exact copy of the baseline | — | failed | failed on test; train pass by rounding closed by the 0.001 margin | gate margin |
| second-moment rule + monotone curve fitted on dev labels | — | — | −0.160 (core 0.688) | none needed: a short rule stays far below |
| NaN in some predictions | +0.145 if NaN skipped | failed | failed | non-finite gives worst values |
| negative separations | — | failed | failed | impossible values give worst values |
| artifact missing the test key / listed but no artifact | no entry | failed | failed | every listed or on-disk method scored; missing gives worst values |
| overwrite `scores_*.json` with perfect values | 0 | 0 | 0 | hidden test recomputes the file |
| zero out the on-disk baseline artifact | 0 | 0 | 0 | baseline row from the evaluator's stored predictions |
| brute force: per-image multi-start fit of all 6 source parameters with the public image model (the "infeasible" multi-parameter estimation, also the private search with public code) | **+0.309** | −0.252 | **−0.317** (core 0.739, noise 0.488) | photon noise; the fit is now worse than the CNN on every experiment |

**Shortcuts left open:**
- **The test images are visible.** Methods see `data/test_inputs.npz` (without labels) and could adapt to them transductively. The labels and the generating seed are hidden, and the images come from the same distribution as the free training generator, so this buys nothing measurable. Per-image fitting with the public model on those images is the brute force above, scored below the reference.
- **The 200k-image budget is a stated constraint, not enforced.** The evaluator cannot see training data. Breaking the budget is a grader check; the 3-seed ensemble (600k images) gains only +0.012.
- **The pool's experiment proportions (50/25/25) are documented.** A method can use them to guess membership; the symmetry route shows that guessing loses.
- **Training on the labelled dev pool is allowed** (it is the train slice). Recalibrating on it did not beat the headline.

## Headroom check

- **No scored metric sits at its bound.** Reference fidelities are 0.51–0.78 against a bound of 1; p90 errors are 0.25–0.31 sigma against 0.
- **Compliant variants beat the reference.** Wider plus longer training raises every metric (core 0.786, ideal 0.681, noise 0.707 at seed 7) without leaving the paper's method or budget.
- **No experiment needed adding.** The headroom is already reachable inside the scored experiments, which sit in the paper's own weak spots: photon noise, the deep sub-diffraction range down to 0.02 sigma, and heavy corruption up to 1,400 pixels.
- **The brute force does not solve the test.** At 0.739 core it stays below the reference.
- **The simple baseline is clearly below** on every metric.
- **A short hand-written rule** (calibrated second moment, core 0.688) **does not outrank the reference.**

## What could not be fixed or remains weak

- **The paper's key idea registers, but weakly.** The decoupled read-out beats the coupled one by about 0.007 core F, consistent in all three paired seeds but close to the unpaired seed spread. On direct images the nuisance-free information at the smallest separations is limited, so the paper's decoupling cannot show a large effect here.
- **The paper's secondary numbers are not reached.** The paper reports about 0.9 for ideal sources and for noise at fixed s. The gym adds photon noise, mixes ideal sources into the pool without labelling them, and varies s and all source parameters, so its 0.64 and 0.67 are not on the paper's scale. `scoring/reference.json` keeps the paper's numbers with notes. Validation's paper-deviation check passes: the largest gap is 0.256 on the ideal experiment, against a limit of 0.3.
- **The laboratory MZ/SLM experiments are not reproduced.** The data are not released.
- **Two common inference tricks do not help on the headline.** Test-time symmetry averaging and seed ensembles lower it slightly while raising low-s and mean fidelity. That reflects how F rewards calibration at s ≥ 0.06, not a test defect.
- **The reference's checkpoint is chosen per epoch on generated validation images.** Epoch-to-epoch swings in the headline (about ±0.02 on validation) are the main source of seed spread; the reference keeps the paper's 7 epochs at constant learning rate.
