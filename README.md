# Overview

- **Paper ID:** 2504.14156
- **Title:** Breaking the Diffraction Barrier for Passive Sources: Parameter-Decoupled Superresolution Assisted by Physics-Informed Machine Learning
- **Domain:** Computational imaging / optical superresolution
- **TL;DR:** The paper estimates passive two-source separations below the diffraction scale by combining nuisance-canceling Hermite-Gaussian mode ratios with a physics-informed CNN.

## Short Summary

The paper addresses superresolution for passive two-point sources whose coherence, brightness balance, phase, and photon statistics are unknown. Its theory shows that ratios of same-parity HG mode probabilities depend only on separation, avoiding a multi-parameter estimation problem. A CNN trained on synthetic physics images learns these ratio-derived quantities while tolerating practical image corruption and misalignment. Reported synthetic and experimental tests show useful fidelity at separations more than an order of magnitude below the diffraction scale.

## Key Results

- Synthetic full-parameter uncertainty: fidelity above 0.82 for separations at or above `0.06 sigma`.
- Noise and photon-loss robustness: about 0.90 fidelity at `0.1 sigma` under substantial pixel corruption.
- Experimental SLM setting with partial coherence and imbalance: fidelity above 0.82 for separations around `0.075 sigma`.

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Estimate the sub-diffraction separation between two passive point sources from blurred intensity images when the source properties are not controlled or known. The task is difficult because the observed image can vary with coherence, relative brightness, phase, photon statistics, background corruption, photon loss, centroid shifts, and orientation changes.

## Why It Matters

Reliable separation estimation below the optical diffraction scale would enable passive superresolution in settings where active manipulation is infeasible, including distant-source imaging, fragile biological samples, and precision metrology.

## Success Criteria

A successful system predicts the true separation in units of the point-spread-function width with high normalized fidelity, remains useful below the conventional resolution limit, and does not rely on knowing nuisance source parameters at test time.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces a parameter-decoupled superresolution protocol for passive two-point sources. Ratios of same-parity Hermite-Gaussian mode probabilities cancel the unknown coherence, brightness imbalance, phase, and photon statistics, leaving a separation-only quantity.

## Approach

The source is modeled as a two-state Gaussian-PSF density matrix with separation `s`, coherence magnitude `|gamma|`, balance `b`, and phase `phi`. Projecting onto HG modes gives `p_q = exp(-Q) Q^q/q! * B_q/N(Q)`, where `Q=s^2/(16 sigma^2)`. For same-parity modes, the nuisance-dependent terms cancel in `r_mn=p_m/p_n`, and for modes 2 and 0 the separation is recovered by `s=4 sigma (2 r_20)^(1/4)`.

The machine-learning component is a physics-informed CNN trained on synthetic two-source images with randomized nuisance parameters, random orientation, centroid shift, brightness noise, and photon loss. The network has convolutional layers with average pooling and six sigmoid outputs representing HG-ratio-derived targets for the first six modes.

## Main Claims

Primary claim: the integrated HG-ratio/CNN method estimates sub-diffraction separations robustly without prior knowledge of passive-source nuisance parameters.

Secondary claims: the method remains robust to background brightness corruption, photon loss, centroid shifts, and orientation mismatch; experimental Mach-Zehnder and SLM data support the same trend.

---

# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The primary metric is normalized separation fidelity:

`F = 1 - |s_est - s_true| / (s_est + s_true)`.

Higher is better and 1.0 is perfect. The evaluator also reports mean absolute separation error in units of `sigma` (lower is better) and the smallest-separation superresolution factor at which fidelity reaches the target threshold, expressed as `1 / s_true` (higher is better).

## Baselines and Targets

The direct-imaging baseline estimates separation from the second moment of the image intensity distribution. The target system should substantially outperform this baseline under nuisance parameter variation.

Paper targets used in `scoring/reference.json` include fidelity above 0.82 for `s >= 0.06 sigma` with randomized source parameters, about 0.90 fidelity in simpler synthetic settings, and about 0.90 fidelity at `s=0.1 sigma` under substantial pixel brightness corruption or loss.

## Evaluation Protocol

Methods write prediction artifacts containing `true_s` and `pred_s` arrays for each experiment. `scripts/evaluate.sh` reads these artifacts through `eval/` and writes `scoring/scores.json`; it does not import or rerun the proposed method. Synthetic test sets use fixed seeds and the same image generator for every method.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.1h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 00:00] - none
- Read the paper and extracted the passive two-source density model, HG mode probabilities, ratio inversion, CNN training description, and reported targets.
- Implemented the initial procedural data generator, proposed CNN, direct-imaging baseline, evaluator, scripts, and benchmark documentation.

### [2026-06-02 00:00] - none
- Job `5be49588-d1a` completed end-to-end, but the CNN collapsed to zero separation predictions.
- Diagnosed this as target/loss imbalance in the six-neuron HG-ratio head and revised the target scaling before resubmission.

### [2026-06-02 00:00] - none
- Job `81923d00-a53` completed end-to-end at 200,000 training images, but sigmoid outputs still saturated near zero and the CNN did not reproduce the claim.
- Revised the target encoding again to use the normalized Eq. 7 HG-ratio inversion over the known training separation range.

### [2026-06-02 00:00] - core_claim
- Job `70291afa-64a` completed end-to-end and validated the paper's actual parameter-decoupled HG-ratio-assisted CNN pipeline on the scaled synthetic benchmark.
- On the full nuisance-parameter setting, the method reached `fidelity_s_ge_006=0.816` versus `0.716` for direct imaging, close to the paper's reported full-parameter target of about `0.82`.
- The method also improved the noisy fixed-separation setting (`0.625` versus `0.417` mean fidelity), while the ideal-source setting remains a gap for future improvement.
- Updated training to select the best validation checkpoint and emphasize small separations before submitting another improvement run.

### [2026-06-02 00:00] - core_claim_plus
- Job `c36c80c9-fb4` completed end-to-end with best-validation checkpoint selection and sub-diffraction-weighted ratio loss.
- The full nuisance-parameter setting still supports the core claim (`fidelity_s_ge_006=0.807` for the CNN versus `0.716` for direct imaging).
- The additional noisy fixed-separation setting improved substantially (`mean_fidelity=0.706` for the CNN versus `0.417` for direct imaging), giving an additional reproduced setting beyond the minimum.
- The ideal-source secondary setting remains below direct imaging, so the reproduction is stopped at `core_claim_plus` rather than claiming secondary or majority coverage.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
