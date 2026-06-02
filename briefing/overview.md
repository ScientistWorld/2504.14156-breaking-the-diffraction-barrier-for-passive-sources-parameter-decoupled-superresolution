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
